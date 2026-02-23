import copy
import gc
import logging
import math
import os
import shutil
import warnings
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from packaging import version
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PretrainedConfig

import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders import StableDiffusionLoraLoaderMixin
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _set_state_dict_into_text_encoder,
    cast_training_params,
    free_memory,
)
from diffusers.utils import (
    check_min_version,
    convert_state_dict_to_diffusers,
    convert_unet_state_dict_to_peft,
    is_wandb_available,
)
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module

from data import DreamBoothDataset, PromptDataset, collate_fn
from models.utils import import_model_class_from_model_name_or_path, encode_prompt
from utils.tokenization import tokenize_prompt
from utils.model_card import save_model_card
from training.validation import log_validation
from losses import DINOv2PerceptualLoss, DINOv3PerceptualLoss

if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.35.0.dev0")

logger = get_logger(__name__)


class DreamBoothLoRATrainer:
    def __init__(self, args):
        self.args = args
        self.accelerator = None

    def setup_accelerator(self):
        """Initialize the accelerator"""
        logging_dir = Path(self.args.output_dir, self.args.logging_dir)

        accelerator_project_config = ProjectConfiguration(
            project_dir=self.args.output_dir, logging_dir=logging_dir
        )

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=self.args.mixed_precision,
            log_with=self.args.report_to,
            project_config=accelerator_project_config,
        )

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            self.accelerator.native_amp = False

        return self.accelerator

    def validate_args(self):
        """Validate training arguments"""
        if self.args.report_to == "wandb" and self.args.hub_token is not None:
            raise ValueError(
                "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
                " Please use `huggingface-cli login` to authenticate with the Hub."
            )

        if self.args.report_to == "wandb":
            if not is_wandb_available():
                raise ImportError(
                    "Make sure to install wandb if you want to use it for logging during training."
                )

        # Currently, it's not possible to do gradient accumulation when training two models with accelerate.accumulate
        if (
            self.args.train_text_encoder
            and self.args.gradient_accumulation_steps > 1
            and self.accelerator.num_processes > 1
        ):
            raise ValueError(
                "Gradient accumulation is not supported when training the text encoder in distributed training. "
                "Please set gradient_accumulation_steps to 1. This feature will be supported in the future."
            )

    def setup_logging(self):
        """Setup logging configuration"""
        # Make one log on every process with the configuration for debugging.
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=logging.INFO,
        )
        logger.info(self.accelerator.state, main_process_only=False)
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

    def generate_class_images(self):
        """Generate class images if prior preservation is enabled"""
        if not self.args.with_prior_preservation:
            return

        class_images_dir = Path(self.args.class_data_dir)
        if not class_images_dir.exists():
            class_images_dir.mkdir(parents=True)
        cur_class_images = len(list(class_images_dir.iterdir()))

        if cur_class_images < self.args.num_class_images:
            torch_dtype = (
                torch.float16
                if self.accelerator.device.type in ("cuda", "xpu")
                else torch.float32
            )
            if self.args.prior_generation_precision == "fp32":
                torch_dtype = torch.float32
            elif self.args.prior_generation_precision == "fp16":
                torch_dtype = torch.float16
            elif self.args.prior_generation_precision == "bf16":
                torch_dtype = torch.bfloat16

            pipeline = DiffusionPipeline.from_pretrained(
                self.args.pretrained_model_name_or_path,
                torch_dtype=torch_dtype,
                safety_checker=None,
                revision=self.args.revision,
                variant=self.args.variant,
            )
            pipeline.set_progress_bar_config(disable=True)

            num_new_images = self.args.num_class_images - cur_class_images
            logger.info(f"Number of class images to sample: {num_new_images}.")

            sample_dataset = PromptDataset(self.args.class_prompt, num_new_images)
            sample_dataloader = torch.utils.data.DataLoader(
                sample_dataset, batch_size=self.args.sample_batch_size
            )

            sample_dataloader = self.accelerator.prepare(sample_dataloader)
            pipeline.to(self.accelerator.device)

            for example in tqdm(
                sample_dataloader,
                desc="Generating class images",
                disable=not self.accelerator.is_local_main_process,
            ):
                images = pipeline(example["prompt"]).images

                for i, image in enumerate(images):
                    hash_image = insecure_hashlib.sha1(image.tobytes()).hexdigest()
                    image_filename = (
                        class_images_dir
                        / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                    )
                    image.save(image_filename)

            del pipeline
            free_memory()

    def create_repository(self):
        """Handle the repository creation"""
        if self.accelerator.is_main_process:
            if self.args.output_dir is not None:
                os.makedirs(self.args.output_dir, exist_ok=True)

            if self.args.push_to_hub:
                repo_id = create_repo(
                    repo_id=self.args.hub_model_id or Path(self.args.output_dir).name,
                    exist_ok=True,
                    token=self.args.hub_token,
                ).repo_id
                return repo_id
        return None

    def load_models(self):
        """Load tokenizer, text encoder, vae, and unet"""
        # Load the tokenizer
        if self.args.tokenizer_name:
            tokenizer = AutoTokenizer.from_pretrained(
                self.args.tokenizer_name, revision=self.args.revision, use_fast=False
            )
        elif self.args.pretrained_model_name_or_path:
            tokenizer = AutoTokenizer.from_pretrained(
                self.args.pretrained_model_name_or_path,
                subfolder="tokenizer",
                revision=self.args.revision,
                use_fast=False,
            )

        # import correct text encoder class
        text_encoder_cls = import_model_class_from_model_name_or_path(
            self.args.pretrained_model_name_or_path, self.args.revision
        )

        # Load scheduler and models
        noise_scheduler = DDPMScheduler.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="scheduler"
        )
        text_encoder = text_encoder_cls.from_pretrained(
            self.args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            revision=self.args.revision,
            variant=self.args.variant,
        )
        try:
            vae = AutoencoderKL.from_pretrained(
                self.args.pretrained_model_name_or_path,
                subfolder="vae",
                revision=self.args.revision,
                variant=self.args.variant,
            )
        except OSError:
            # IF does not have a VAE so let's just set it to None
            vae = None

        unet = UNet2DConditionModel.from_pretrained(
            self.args.pretrained_model_name_or_path,
            subfolder="unet",
            revision=self.args.revision,
            variant=self.args.variant,
        )

        return tokenizer, text_encoder, vae, unet, noise_scheduler

    def configure_lora(self, unet, text_encoder):
        """Configure LoRA for unet and text encoder"""
        # We only train the additional adapter LoRA layers
        unet.requires_grad_(False)
        text_encoder.requires_grad_(False)

        # now we will add new LoRA weights to the attention layers
        unet_lora_config = LoraConfig(
            r=self.args.rank,
            lora_alpha=self.args.rank,
            lora_dropout=self.args.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=[
                "to_q",
                "to_k",
                "to_v",
                "to_out.0",
                "add_k_proj",
                "add_v_proj",
            ],
        )
        unet.add_adapter(unet_lora_config)

        # The text encoder comes from 🤗 transformers, we will also attach adapters to it.
        if self.args.train_text_encoder:
            text_lora_config = LoraConfig(
                r=self.args.rank,
                lora_alpha=self.args.rank,
                lora_dropout=self.args.lora_dropout,
                init_lora_weights="gaussian",
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            )
            text_encoder.add_adapter(text_lora_config)

    def setup_hooks(self, unet, text_encoder):
        """Setup save and load hooks for accelerator"""

        def unwrap_model(model):
            model = self.accelerator.unwrap_model(model)
            model = model._orig_mod if is_compiled_module(model) else model
            return model

        # create custom saving & loading hooks
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                unet_lora_layers_to_save = None
                text_encoder_lora_layers_to_save = None

                for model in models:
                    if isinstance(model, type(unwrap_model(unet))):
                        unet_lora_layers_to_save = convert_state_dict_to_diffusers(
                            get_peft_model_state_dict(model)
                        )
                    elif isinstance(model, type(unwrap_model(text_encoder))):
                        text_encoder_lora_layers_to_save = (
                            convert_state_dict_to_diffusers(
                                get_peft_model_state_dict(model)
                            )
                        )
                    else:
                        raise ValueError(f"unexpected save model: {model.__class__}")

                    # make sure to pop weight so that corresponding model is not saved again
                    weights.pop()

                StableDiffusionLoraLoaderMixin.save_lora_weights(
                    output_dir,
                    unet_lora_layers=unet_lora_layers_to_save,
                    text_encoder_lora_layers=text_encoder_lora_layers_to_save,
                )

        def load_model_hook(models, input_dir):
            unet_ = None
            text_encoder_ = None

            while len(models) > 0:
                model = models.pop()

                if isinstance(model, type(unwrap_model(unet))):
                    unet_ = model
                elif isinstance(model, type(unwrap_model(text_encoder))):
                    text_encoder_ = model
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")

            lora_state_dict, network_alphas = (
                StableDiffusionLoraLoaderMixin.lora_state_dict(input_dir)
            )

            unet_state_dict = {
                f"{k.replace('unet.', '')}": v
                for k, v in lora_state_dict.items()
                if k.startswith("unet.")
            }
            unet_state_dict = convert_unet_state_dict_to_peft(unet_state_dict)
            incompatible_keys = set_peft_model_state_dict(
                unet_, unet_state_dict, adapter_name="default"
            )

            if incompatible_keys is not None:
                # check only for unexpected keys
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                        f" {unexpected_keys}. "
                    )

            if self.args.train_text_encoder:
                _set_state_dict_into_text_encoder(
                    lora_state_dict, prefix="text_encoder.", text_encoder=text_encoder_
                )

            # Make sure the trainable params are in float32
            if self.args.mixed_precision == "fp16":
                models = [unet_]
                if self.args.train_text_encoder:
                    models.append(text_encoder_)

                # only upcast trainable parameters (LoRA) into fp32
                cast_training_params(models, dtype=torch.float32)

        self.accelerator.register_save_state_pre_hook(save_model_hook)
        self.accelerator.register_load_state_pre_hook(load_model_hook)

    def train(self):
        """Main training function"""
        # Setup
        self.setup_accelerator()
        self.validate_args()
        self.setup_logging()

        # If passed along, set the training seed now.
        if self.args.seed is not None:
            set_seed(self.args.seed)

        # Generate class images if prior preservation is enabled
        self.generate_class_images()

        # Create repository
        repo_id = self.create_repository()

        # Load models
        tokenizer, text_encoder, vae, unet, noise_scheduler = self.load_models()

        # Freeze models and configure LoRA
        if vae is not None:
            vae.requires_grad_(False)

        self.configure_lora(unet, text_encoder)

        # For mixed precision training we cast all non-trainable weights
        weight_dtype = torch.float32
        if self.accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif self.accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16

        # Move models to device and cast to weight_dtype
        unet.to(self.accelerator.device, dtype=weight_dtype)
        if vae is not None:
            vae.to(self.accelerator.device, dtype=weight_dtype)
        text_encoder.to(self.accelerator.device, dtype=weight_dtype)

        # Enable xformers if requested
        if self.args.enable_xformers_memory_efficient_attention:
            if is_xformers_available():
                import xformers

                xformers_version = version.parse(xformers.__version__)
                if xformers_version == version.parse("0.0.16"):
                    logger.warning(
                        "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                    )
                unet.enable_xformers_memory_efficient_attention()
            else:
                raise ValueError(
                    "xformers is not available. Make sure it is installed correctly"
                )

        if self.args.gradient_checkpointing:
            unet.enable_gradient_checkpointing()
            if self.args.train_text_encoder:
                text_encoder.gradient_checkpointing_enable()

        # Setup hooks
        self.setup_hooks(unet, text_encoder)

        # Initialize DINOv2 perceptual loss if requested
        dinov2_loss_fn = None
        if self.args.use_dinov2_loss:
            logger.info(f"Initializing DINOv2 perceptual loss (model={self.args.dinov2_model_name}, weight={self.args.dinov2_loss_weight})")
            dinov2_loss_fn = DINOv2PerceptualLoss(
                model_name=self.args.dinov2_model_name,
                feature_layers=self.args.dinov2_feature_layers,
                loss_type=self.args.dinov2_loss_type,
                normalize_features=True,
                resize_input=True,
                device=self.accelerator.device
            )
            # Move to device and set to eval mode
            dinov2_loss_fn.to(self.accelerator.device)
            dinov2_loss_fn.eval()
            logger.info("DINOv2 perceptual loss initialized successfully")

        # Initialize DINOv3 perceptual loss if requested
        dinov3_loss_fn = None
        if self.args.use_dinov3_loss:
            logger.info(f"Initializing DINOv3 perceptual loss (model={self.args.dinov3_model_name}, weight={self.args.dinov3_loss_weight})")
            dinov3_loss_fn = DINOv3PerceptualLoss(
                model_name=self.args.dinov3_model_name,
                feature_layers=self.args.dinov3_feature_layers,
                loss_type=self.args.dinov3_loss_type,
                normalize_features=True,
                resize_input=True,
                device=self.accelerator.device
            )
            # Move to device and set to eval mode
            dinov3_loss_fn.to(self.accelerator.device)
            dinov3_loss_fn.eval()
            logger.info("DINOv3 perceptual loss initialized successfully")

        # Enable TF32 for faster training on Ampere GPUs
        if self.args.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True

        if self.args.scale_lr:
            self.args.learning_rate = (
                self.args.learning_rate
                * self.args.gradient_accumulation_steps
                * self.args.train_batch_size
                * self.accelerator.num_processes
            )

        # Make sure the trainable params are in float32.
        if self.args.mixed_precision == "fp16":
            models = [unet]
            if self.args.train_text_encoder:
                models.append(text_encoder)

            # only upcast trainable parameters (LoRA) into fp32
            cast_training_params(models, dtype=torch.float32)

        # Setup optimizer
        if self.args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError:
                raise ImportError(
                    "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
                )

            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW

        # Optimizer creation
        params_to_optimize = list(filter(lambda p: p.requires_grad, unet.parameters()))
        if self.args.train_text_encoder:
            params_to_optimize = params_to_optimize + list(
                filter(lambda p: p.requires_grad, text_encoder.parameters())
            )

        optimizer = optimizer_class(
            params_to_optimize,
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            weight_decay=self.args.adam_weight_decay,
            eps=self.args.adam_epsilon,
        )

        # Precompute text embeddings if requested
        if self.args.pre_compute_text_embeddings:

            def compute_text_embeddings(prompt):
                with torch.no_grad():
                    text_inputs = tokenize_prompt(
                        tokenizer,
                        prompt,
                        tokenizer_max_length=self.args.tokenizer_max_length,
                    )
                    prompt_embeds = encode_prompt(
                        text_encoder,
                        text_inputs.input_ids,
                        text_inputs.attention_mask,
                        text_encoder_use_attention_mask=self.args.text_encoder_use_attention_mask,
                    )

                return prompt_embeds

            # Compute embeddings for both blend and fg prompts
            pre_computed_encoder_hidden_states_blend = compute_text_embeddings(
                self.args.instance_prompt_blend
            )
            pre_computed_encoder_hidden_states_fg = compute_text_embeddings(
                self.args.instance_prompt_fg
            )
            validation_prompt_negative_prompt_embeds = compute_text_embeddings("")

            if self.args.validation_prompt is not None:
                validation_prompt_encoder_hidden_states = compute_text_embeddings(
                    self.args.validation_prompt
                )
            else:
                validation_prompt_encoder_hidden_states = None

            text_encoder = None
            tokenizer = None

            gc.collect()
            free_memory()
        else:
            pre_computed_encoder_hidden_states_blend = None
            pre_computed_encoder_hidden_states_fg = None
            validation_prompt_encoder_hidden_states = None
            validation_prompt_negative_prompt_embeds = None

        # Dataset and DataLoaders creation:
        train_dataset = DreamBoothDataset(
            instance_data_root=self.args.instance_data_dir,
            instance_prompt_blend=self.args.instance_prompt_blend,
            instance_prompt_fg=self.args.instance_prompt_fg,
            class_data_root=(
                self.args.class_data_dir if self.args.with_prior_preservation else None
            ),
            class_prompt=self.args.class_prompt,
            class_num=self.args.num_class_images,
            tokenizer=tokenizer,
            size=self.args.resolution,
            center_crop=self.args.center_crop,
            encoder_hidden_states=pre_computed_encoder_hidden_states_blend,  # For blend
            instance_prompt_encoder_hidden_states=pre_computed_encoder_hidden_states_fg,  # For fg
            tokenizer_max_length=self.args.tokenizer_max_length,
            mvtec_name=self.args.mvtec_name,
            mvtec_anamaly_name=self.args.mvtec_anamaly_name,
        )

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.args.train_batch_size,
            shuffle=True,
            collate_fn=lambda examples: collate_fn(
                examples, self.args.with_prior_preservation
            ),
            num_workers=self.args.dataloader_num_workers,
        )

        # Scheduler and math around the number of training steps.
        num_warmup_steps_for_scheduler = (
            self.args.lr_warmup_steps * self.accelerator.num_processes
        )
        if self.args.max_train_steps is None:
            len_train_dataloader_after_sharding = math.ceil(
                len(train_dataloader) / self.accelerator.num_processes
            )
            num_update_steps_per_epoch = math.ceil(
                len_train_dataloader_after_sharding
                / self.args.gradient_accumulation_steps
            )
            num_training_steps_for_scheduler = (
                self.args.num_train_epochs
                * self.accelerator.num_processes
                * num_update_steps_per_epoch
            )
        else:
            num_training_steps_for_scheduler = (
                self.args.max_train_steps * self.accelerator.num_processes
            )

        lr_scheduler = get_scheduler(
            self.args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps_for_scheduler,
            num_training_steps=num_training_steps_for_scheduler,
            num_cycles=self.args.lr_num_cycles,
            power=self.args.lr_power,
        )

        # Prepare everything with our `accelerator`.
        if self.args.train_text_encoder:
            unet, text_encoder, optimizer, train_dataloader, lr_scheduler = (
                self.accelerator.prepare(
                    unet, text_encoder, optimizer, train_dataloader, lr_scheduler
                )
            )
        else:
            unet, optimizer, train_dataloader, lr_scheduler = self.accelerator.prepare(
                unet, optimizer, train_dataloader, lr_scheduler
            )

        # We need to recalculate our total training steps
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / self.args.gradient_accumulation_steps
        )
        if self.args.max_train_steps is None:
            self.args.max_train_steps = (
                self.args.num_train_epochs * num_update_steps_per_epoch
            )
            if num_training_steps_for_scheduler != self.args.max_train_steps:
                logger.warning(
                    f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                    f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                    f"This inconsistency may result in the learning rate scheduler not functioning properly."
                )

        # Afterwards we recalculate our number of training epochs
        self.args.num_train_epochs = math.ceil(
            self.args.max_train_steps / num_update_steps_per_epoch
        )

        # We need to initialize the trackers we use
        if self.accelerator.is_main_process:
            tracker_config = vars(copy.deepcopy(self.args))
            tracker_config.pop("validation_images")
            # Convert list to string for TensorBoard compatibility
            if "dinov2_feature_layers" in tracker_config and isinstance(tracker_config["dinov2_feature_layers"], list):
                tracker_config["dinov2_feature_layers"] = str(tracker_config["dinov2_feature_layers"])
            if "dinov3_feature_layers" in tracker_config and isinstance(tracker_config["dinov3_feature_layers"], list):
                tracker_config["dinov3_feature_layers"] = str(tracker_config["dinov3_feature_layers"])
            self.accelerator.init_trackers("dreambooth-lora", config=tracker_config)

        # Train!
        total_batch_size = (
            self.args.train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )

        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
        logger.info(f"  Num Epochs = {self.args.num_train_epochs}")
        logger.info(
            f"  Instantaneous batch size per device = {self.args.train_batch_size}"
        )
        logger.info(
            f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
        )
        logger.info(
            f"  Gradient Accumulation steps = {self.args.gradient_accumulation_steps}"
        )
        logger.info(f"  Total optimization steps = {self.args.max_train_steps}")
        global_step = 0
        first_epoch = 0

        # Potentially load in the weights and states from a previous save
        if self.args.resume_from_checkpoint:
            if self.args.resume_from_checkpoint != "latest":
                # Check if it's a full path or just a checkpoint name
                if os.path.exists(self.args.resume_from_checkpoint):
                    # It's a full path
                    checkpoint_path = self.args.resume_from_checkpoint
                    path = os.path.basename(checkpoint_path)
                else:
                    # It's just a checkpoint name in the output_dir
                    path = os.path.basename(self.args.resume_from_checkpoint)
                    checkpoint_path = os.path.join(self.args.output_dir, path)
            else:
                # Get the most recent checkpoint
                dirs = os.listdir(self.args.output_dir)
                dirs = [d for d in dirs if d.startswith("checkpoint")]
                dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
                path = dirs[-1] if len(dirs) > 0 else None
                checkpoint_path = os.path.join(self.args.output_dir, path) if path else None

            if checkpoint_path is None or not os.path.exists(checkpoint_path):
                self.accelerator.print(
                    f"Checkpoint '{self.args.resume_from_checkpoint}' does not exist. Starting a new training run."
                )
                self.args.resume_from_checkpoint = None
                initial_global_step = 0
            else:
                self.accelerator.print(f"Resuming from checkpoint {checkpoint_path}")
                self.accelerator.load_state(checkpoint_path)
                global_step = int(path.split("-")[1])

                initial_global_step = global_step
                first_epoch = global_step // num_update_steps_per_epoch
        else:
            initial_global_step = 0

        progress_bar = tqdm(
            range(0, self.args.max_train_steps),
            initial=initial_global_step,
            desc="Steps",
            # Only show the progress bar once on each machine.
            disable=not self.accelerator.is_local_main_process,
        )

        for epoch in range(first_epoch, self.args.num_train_epochs):
            unet.train()
            if self.args.train_text_encoder:
                text_encoder.train()
            for step, batch in enumerate(train_dataloader):
                with self.accelerator.accumulate(unet):
                    pixel_value_blends = batch["pixel_value_blends"].to(
                        dtype=weight_dtype
                    )
                    pixel_value_fgs = batch["pixel_value_fgs"].to(dtype=weight_dtype)

                    if vae is not None:
                        # Convert images to latent space
                        model_input_blend = vae.encode(
                            pixel_value_blends
                        ).latent_dist.sample()
                        model_input_blend = (
                            model_input_blend * vae.config.scaling_factor
                        )
                        model_input_fg = vae.encode(
                            pixel_value_fgs
                        ).latent_dist.sample()
                        model_input_fg = model_input_fg * vae.config.scaling_factor
                    else:
                        model_input_blend = pixel_value_blends
                        model_input_fg = pixel_value_fgs

                    # Sample noise that we'll add to the latents
                    # Use SHARED noise for spatial alignment between blend and fg
                    noise = torch.randn_like(model_input_blend)
                    noise_blend = noise
                    noise_fg = noise

                    bsz, channels, height, width = model_input_blend.shape
                    # Sample a random timestep for each image
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=model_input_blend.device,
                    )
                    timesteps = timesteps.long()

                    # Add noise to the model input according to the noise magnitude at each timestep
                    # (this is the forward diffusion process)
                    noisy_model_input_blend = noise_scheduler.add_noise(
                        model_input_blend, noise_blend, timesteps
                    )
                    noisy_model_input_fg = noise_scheduler.add_noise(
                        model_input_fg, noise_fg, timesteps
                    )

                    # Combine blend and fg for dual training (DualAnoDiff style)
                    noisy_model_input = torch.cat([noisy_model_input_blend.unsqueeze(1), noisy_model_input_fg.unsqueeze(1)], dim=1)
                    noisy_model_input = einops.rearrange(noisy_model_input, 'b f c w h -> (b f) c w h')

                    noise = torch.cat([noise_blend.unsqueeze(1), noise_fg.unsqueeze(1)], dim=1)
                    noise = einops.rearrange(noise, 'b f c w h -> (b f) c w h')

                    model_input = torch.cat([model_input_blend.unsqueeze(1), model_input_fg.unsqueeze(1)], dim=1)
                    model_input = einops.rearrange(model_input, 'b f c w h -> (b f) c w h')

                    # Get the text embedding for conditioning (dual encoding for blend and fg)
                    if self.args.pre_compute_text_embeddings:
                        # For pre-computed embeddings, we need both blend and fg embeddings
                        encoder_hidden_states_blend = batch["input_id_blends"]
                        encoder_hidden_states_fg = batch["input_id_fgs"]
                    else:
                        encoder_hidden_states_blend = encode_prompt(
                            text_encoder,
                            batch["input_id_blends"],
                            batch["attention_mask_blend"],
                            text_encoder_use_attention_mask=self.args.text_encoder_use_attention_mask,
                        )
                        encoder_hidden_states_fg = encode_prompt(
                            text_encoder,
                            batch["input_id_fgs"],
                            batch["attention_mask_fg"],
                            text_encoder_use_attention_mask=self.args.text_encoder_use_attention_mask,
                        )

                    # Combine encoder states for dual training
                    encoder_hidden_states = torch.cat([encoder_hidden_states_blend.unsqueeze(1), encoder_hidden_states_fg.unsqueeze(1)], dim=1)
                    encoder_hidden_states = einops.rearrange(encoder_hidden_states, 'b f l c -> (b f) l c')

                    # Check if UNet expects concatenated inputs
                    _, channels, _, _ = noisy_model_input_blend.shape
                    if (
                        self.accelerator.unwrap_model(unet).config.in_channels
                        == channels * 2
                    ):
                        noisy_model_input = torch.cat(
                            [noisy_model_input, noisy_model_input], dim=1
                        )

                    # Duplicate timesteps for both blend and fg
                    timesteps_dual = torch.cat([timesteps.unsqueeze(1), timesteps.unsqueeze(1)], dim=1)
                    timesteps_dual = einops.rearrange(timesteps_dual, 'b f -> (b f)')

                    if self.args.class_labels_conditioning == "timesteps":
                        class_labels = timesteps_dual
                    else:
                        class_labels = None

                    # Predict the noise residual
                    model_pred = unet(
                        noisy_model_input,
                        timesteps_dual,
                        encoder_hidden_states,
                        class_labels=class_labels,
                        return_dict=False,
                    )[0]

                    # if model predicts variance, throw away the prediction
                    if model_pred.shape[1] == 6:
                        model_pred, _ = torch.chunk(model_pred, 2, dim=1)

                    # Get the target for loss depending on the prediction type
                    if noise_scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif noise_scheduler.config.prediction_type == "v_prediction":
                        target = noise_scheduler.get_velocity(
                            model_input, noise, timesteps_dual
                        )
                    else:
                        raise ValueError(
                            f"Unknown prediction type {noise_scheduler.config.prediction_type}"
                        )

                    if self.args.with_prior_preservation:
                        # Chunk the noise and model_pred into two parts
                        model_pred, model_pred_prior = torch.chunk(model_pred, 2, dim=0)
                        target, target_prior = torch.chunk(target, 2, dim=0)

                        # Compute instance loss
                        loss = F.mse_loss(
                            model_pred.float(), target.float(), reduction="mean"
                        )

                        # Compute prior loss
                        prior_loss = F.mse_loss(
                            model_pred_prior.float(),
                            target_prior.float(),
                            reduction="mean",
                        )

                        # Add the prior loss to the instance loss.
                        loss = loss + self.args.prior_loss_weight * prior_loss
                    else:
                        loss = F.mse_loss(
                            model_pred.float(), target.float(), reduction="mean"
                        )

                    # Add spatial alignment loss between blend and fg noise predictions
                    if self.args.use_alignment_loss:
                        # model_pred shape: [batch*2, c, h, w] = [blend_0, fg_0, blend_1, fg_1, ...]
                        # Extract blend and fg predictions
                        blend_indices = torch.arange(0, model_pred.shape[0], 2, device=model_pred.device)
                        fg_indices = torch.arange(1, model_pred.shape[0], 2, device=model_pred.device)

                        model_pred_blend = model_pred[blend_indices]
                        model_pred_fg = model_pred[fg_indices]

                        # Alignment loss: encourage blend and fg to have similar spatial structure
                        # Use low-frequency alignment to preserve spatial structure while allowing different details
                        # Downsample to get low-frequency components
                        kernel_size = 8
                        model_pred_blend_low = F.avg_pool2d(model_pred_blend, kernel_size, stride=kernel_size)
                        model_pred_fg_low = F.avg_pool2d(model_pred_fg, kernel_size, stride=kernel_size)

                        alignment_loss = F.mse_loss(
                            model_pred_blend_low.float(),
                            model_pred_fg_low.float(),
                            reduction="mean"
                        )

                        loss = loss + self.args.alignment_loss_weight * alignment_loss

                    # Add DINOv2 perceptual loss if enabled
                    if dinov2_loss_fn is not None and vae is not None:
                        # Stage 2 dual training: Batch contains blend and fg images interleaved
                        # After einops.rearrange (line 783): [blend_0, fg_0, blend_1, fg_1, ...]
                        # DINOv2 loss is computed only on blend images (full anomaly images)

                        # Handle prior preservation: extract only instance part if needed
                        if self.args.with_prior_preservation:
                            # After chunking in line 860, model_pred already contains only instance part
                            # We also need to extract instance part from noisy_model_input and model_input
                            noisy_latents_for_dinov2 = torch.chunk(noisy_model_input, 2, dim=0)[0]
                            target_latents_for_dinov2 = torch.chunk(model_input, 2, dim=0)[0]
                        else:
                            noisy_latents_for_dinov2 = noisy_model_input
                            target_latents_for_dinov2 = model_input

                        # Extract blend from interleaved [blend, fg, blend, fg, ...]
                        # Even indices (0, 2, 4, ...) are blend, odd indices are fg
                        blend_indices = torch.arange(
                            0, model_pred.shape[0], 2, device=model_pred.device
                        )

                        model_pred_blend = model_pred[blend_indices]
                        noisy_latents_blend = noisy_latents_for_dinov2[blend_indices]
                        target_latents_blend = model_input_blend  # Use pre-separated blend latents

                        # Get noise schedule alphas
                        alphas_cumprod = noise_scheduler.alphas_cumprod.to(
                            device=target_latents_blend.device,
                            dtype=target_latents_blend.dtype
                        )
                        alpha_t = alphas_cumprod[timesteps].reshape(-1, 1, 1, 1)

                        # Reconstruct clean latents from noisy latents and predicted noise
                        # Following the DDPM formulation: x0 = (xt - sqrt(1-alpha_t) * noise) / sqrt(alpha_t)
                        if noise_scheduler.config.prediction_type == "epsilon":
                            # model_pred is noise prediction
                            sqrt_alpha_t = torch.sqrt(alpha_t)
                            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

                            # Predicted clean latents
                            pred_original_sample = (
                                noisy_latents_blend - sqrt_one_minus_alpha_t * model_pred_blend
                            ) / sqrt_alpha_t
                            # Target clean latents (ground truth)
                            target_original_sample = target_latents_blend

                        elif noise_scheduler.config.prediction_type == "v_prediction":
                            # For v-prediction
                            pred_original_sample = (
                                torch.sqrt(alpha_t) * noisy_latents_blend
                            ) - (torch.sqrt(1 - alpha_t) * model_pred_blend)
                            target_original_sample = target_latents_blend
                        else:
                            raise ValueError(
                                f"Unknown prediction type {noise_scheduler.config.prediction_type}"
                            )

                        # Decode to pixel space
                        pred_original_sample = pred_original_sample / vae.config.scaling_factor
                        target_original_sample = target_original_sample / vae.config.scaling_factor

                        # Clamp for numerical stability
                        pred_original_sample = torch.clamp(pred_original_sample, -10, 10)
                        target_original_sample = torch.clamp(target_original_sample, -10, 10)

                        # Decode latents to images
                        pred_pixels = vae.decode(pred_original_sample.to(weight_dtype)).sample
                        with torch.no_grad():
                            target_pixels = vae.decode(target_original_sample.to(weight_dtype)).sample

                        # Compute perceptual loss
                        perceptual_loss = dinov2_loss_fn(pred_pixels, target_pixels)

                        # Add weighted perceptual loss to total loss
                        loss = loss + self.args.dinov2_loss_weight * perceptual_loss

                    # Add DINOv3 perceptual loss if enabled
                    if dinov3_loss_fn is not None and vae is not None:
                        # Reuse the same decoded pixels from DINOv2 loss computation if available
                        # Otherwise, decode the latents (same logic as DINOv2)
                        if dinov2_loss_fn is None:
                            # Handle prior preservation: extract only instance part if needed
                            if self.args.with_prior_preservation:
                                noisy_latents_for_dinov3 = torch.chunk(noisy_model_input, 2, dim=0)[0]
                                target_latents_for_dinov3 = torch.chunk(model_input, 2, dim=0)[0]
                            else:
                                noisy_latents_for_dinov3 = noisy_model_input
                                target_latents_for_dinov3 = model_input

                            # Extract blend from interleaved [blend, fg, blend, fg, ...]
                            blend_indices = torch.arange(
                                0, model_pred.shape[0], 2, device=model_pred.device
                            )

                            model_pred_blend = model_pred[blend_indices]
                            noisy_latents_blend = noisy_latents_for_dinov3[blend_indices]
                            target_latents_blend = model_input_blend

                            # Get noise schedule alphas
                            alphas_cumprod = noise_scheduler.alphas_cumprod.to(
                                device=target_latents_blend.device,
                                dtype=target_latents_blend.dtype
                            )
                            alpha_t = alphas_cumprod[timesteps].reshape(-1, 1, 1, 1)

                            # Reconstruct clean latents
                            if noise_scheduler.config.prediction_type == "epsilon":
                                sqrt_alpha_t = torch.sqrt(alpha_t)
                                sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
                                pred_original_sample = (
                                    noisy_latents_blend - sqrt_one_minus_alpha_t * model_pred_blend
                                ) / sqrt_alpha_t
                                target_original_sample = target_latents_blend
                            elif noise_scheduler.config.prediction_type == "v_prediction":
                                pred_original_sample = (
                                    torch.sqrt(alpha_t) * noisy_latents_blend
                                ) - (torch.sqrt(1 - alpha_t) * model_pred_blend)
                                target_original_sample = target_latents_blend
                            else:
                                raise ValueError(
                                    f"Unknown prediction type {noise_scheduler.config.prediction_type}"
                                )

                            # Decode to pixel space
                            pred_original_sample = pred_original_sample / vae.config.scaling_factor
                            target_original_sample = target_original_sample / vae.config.scaling_factor

                            # Clamp for numerical stability
                            pred_original_sample = torch.clamp(pred_original_sample, -10, 10)
                            target_original_sample = torch.clamp(target_original_sample, -10, 10)

                            # Decode latents to images
                            pred_pixels = vae.decode(pred_original_sample.to(weight_dtype)).sample
                            with torch.no_grad():
                                target_pixels = vae.decode(target_original_sample.to(weight_dtype)).sample

                        # Compute DINOv3 perceptual loss
                        perceptual_loss_v3 = dinov3_loss_fn(pred_pixels, target_pixels)

                        # Add weighted perceptual loss to total loss
                        loss = loss + self.args.dinov3_loss_weight * perceptual_loss_v3

                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            params_to_optimize, self.args.max_grad_norm
                        )
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1

                    if self.accelerator.is_main_process:
                        if global_step % self.args.checkpointing_steps == 0:
                            # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                            if self.args.checkpoints_total_limit is not None:
                                checkpoints = os.listdir(self.args.output_dir)
                                checkpoints = [
                                    d for d in checkpoints if d.startswith("checkpoint")
                                ]
                                checkpoints = sorted(
                                    checkpoints, key=lambda x: int(x.split("-")[1])
                                )

                                # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                                if (
                                    len(checkpoints)
                                    >= self.args.checkpoints_total_limit
                                ):
                                    num_to_remove = (
                                        len(checkpoints)
                                        - self.args.checkpoints_total_limit
                                        + 1
                                    )
                                    removing_checkpoints = checkpoints[0:num_to_remove]

                                    logger.info(
                                        f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                    )
                                    logger.info(
                                        f"removing checkpoints: {', '.join(removing_checkpoints)}"
                                    )

                                    for removing_checkpoint in removing_checkpoints:
                                        removing_checkpoint = os.path.join(
                                            self.args.output_dir, removing_checkpoint
                                        )
                                        shutil.rmtree(removing_checkpoint)

                            save_path = os.path.join(
                                self.args.output_dir, f"checkpoint-{global_step}"
                            )
                            self.accelerator.save_state(save_path)
                            logger.info(f"Saved state to {save_path}")

                logs = {
                    "loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                }
                progress_bar.set_postfix(**logs)
                self.accelerator.log(logs, step=global_step)

                if global_step >= self.args.max_train_steps:
                    break

            if self.accelerator.is_main_process:
                if (
                    self.args.validation_prompt is not None
                    and epoch % self.args.validation_epochs == 0
                ):
                    # create pipeline
                    pipeline = DiffusionPipeline.from_pretrained(
                        self.args.pretrained_model_name_or_path,
                        unet=self.accelerator.unwrap_model(unet),
                        text_encoder=(
                            None
                            if self.args.pre_compute_text_embeddings
                            else self.accelerator.unwrap_model(text_encoder)
                        ),
                        revision=self.args.revision,
                        variant=self.args.variant,
                        torch_dtype=weight_dtype,
                    )

                    if self.args.pre_compute_text_embeddings:
                        pipeline_args = {
                            "prompt_embeds": validation_prompt_encoder_hidden_states,
                            "negative_prompt_embeds": validation_prompt_negative_prompt_embeds,
                        }
                    else:
                        pipeline_args = {"prompt": self.args.validation_prompt}

                    images = log_validation(
                        pipeline,
                        self.args,
                        self.accelerator,
                        pipeline_args,
                        epoch,
                        torch_dtype=weight_dtype,
                    )

        # Save the lora layers
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            unet = self.accelerator.unwrap_model(unet)
            unet = unet.to(torch.float32)

            unet_lora_state_dict = convert_state_dict_to_diffusers(
                get_peft_model_state_dict(unet)
            )

            if self.args.train_text_encoder:
                text_encoder = self.accelerator.unwrap_model(text_encoder)
                text_encoder_state_dict = convert_state_dict_to_diffusers(
                    get_peft_model_state_dict(text_encoder)
                )
            else:
                text_encoder_state_dict = None

            StableDiffusionLoraLoaderMixin.save_lora_weights(
                save_directory=self.args.output_dir,
                unet_lora_layers=unet_lora_state_dict,
                text_encoder_lora_layers=text_encoder_state_dict,
            )

            # Final inference
            # Load previous pipeline
            pipeline = DiffusionPipeline.from_pretrained(
                self.args.pretrained_model_name_or_path,
                revision=self.args.revision,
                variant=self.args.variant,
                torch_dtype=weight_dtype,
            )

            # load attention processors
            pipeline.load_lora_weights(
                self.args.output_dir, weight_name="pytorch_lora_weights.safetensors"
            )

            # run inference
            images = []
            if self.args.validation_prompt and self.args.num_validation_images > 0:
                pipeline_args = {
                    "prompt": self.args.validation_prompt,
                    "num_inference_steps": self.args.num_inference_steps,
                }
                images = log_validation(
                    pipeline,
                    self.args,
                    self.accelerator,
                    pipeline_args,
                    epoch,
                    is_final_validation=True,
                    torch_dtype=weight_dtype,
                )

            if self.args.push_to_hub:
                save_model_card(
                    repo_id,
                    images=images,
                    base_model=self.args.pretrained_model_name_or_path,
                    train_text_encoder=self.args.train_text_encoder,
                    prompt=self.args.instance_prompt_blend,
                    repo_folder=self.args.output_dir,
                    pipeline=pipeline,
                )
                upload_folder(
                    repo_id=repo_id,
                    folder_path=self.args.output_dir,
                    commit_message="End of training",
                    ignore_patterns=["step_*", "epoch_*"],
                )

        self.accelerator.end_training()
