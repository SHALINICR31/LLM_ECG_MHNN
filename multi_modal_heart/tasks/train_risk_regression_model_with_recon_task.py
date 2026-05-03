# %% code is partly adapted from survival4D project in github: https://github.com/UK-Digital-Heart-Project/4Dsurvival
## this script is used to train the survival regression model with the reconstruction task (with dropout) as originally proposed in the paper
## 1. load the model
## 2. train the survival model with the reconstruction task
## 3. test the model
## 4. save the model

from pytorch_lightning.loggers import TensorBoardLogger
import argparse
import os
import random
from pathlib import Path
import sys
import numpy as np
from scipy.stats import zscore
import pandas as pd
import torch
import pytorch_lightning as pl
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
import torch.nn as nn
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import Tensor


sys.path.append("./")
from multi_modal_heart.model.ecg_net_attention import ECGAttentionAE
from multi_modal_heart.model.ecg_net import ECGAE
from multi_modal_heart.model.ecg_net import BenchmarkClassifier
from multi_modal_heart.common.scheduler import get_cosine_schedule_with_warmup
from multi_modal_heart.ECG.ecg_utils import batch_lead_mask
from multi_modal_heart.model.marcel_ECG_network import ECGMarcelVAE


# ---------------------------------------------------------------------------
# Cox loss utilities
# ---------------------------------------------------------------------------

def cox_loss(theta: Tensor, delta: Tensor, time: Tensor) -> Tensor:
    """
    Compute Cox proportional hazards loss.

    Args:
        theta (Tensor): shape (batch_size,) or (batch_size, 1)
        delta (Tensor): event indicator, shape (batch_size,) or (batch_size, 1)
        time  (Tensor): event/censoring time, same shape

    Returns:
        Tensor: scalar Cox loss
    """
    if not is_valid_cox_batch(delta, time):
        return theta.sum() * 0

    time = time.reshape(-1)
    theta = theta.reshape(-1, 1)
    risk_mat = (time >= time[:, None]).float()
    loss_cox = (
        theta.reshape(-1) - logsumexp(theta.T, mask=risk_mat, dim=1)
    ) * delta.reshape(-1)
    loss_cox = loss_cox.sum() / delta.sum()
    return -loss_cox


def is_valid_cox_batch(delta: Tensor, time: Tensor) -> bool:
    """Return True only when the batch has at least one uncensored event with a non-empty risk set."""
    risk_matrix = (time >= time[:, None]).float()
    return ((risk_matrix.sum(dim=1) * delta.reshape(-1)) > 1).any()


def logsumexp(
    input_tensor: Tensor,
    mask: Tensor = None,
    dim: int = None,
    keepdim: bool = False,
) -> Tensor:
    if dim is None:
        input_tensor, dim = input_tensor.view(-1), 0
    max_value, _ = torch.max(input_tensor, dim=dim, keepdim=True)
    input_tensor = input_tensor - max_value
    res = torch.exp(input_tensor)
    if mask is not None:
        res = res * mask
    res = torch.log(torch.sum(res, dim=dim, keepdim=keepdim) + 1e-8)
    return res + max_value.squeeze(dim) if not keepdim else res + max_value


# ---------------------------------------------------------------------------
# Learning-rate finder callback
# ---------------------------------------------------------------------------

class FineTuneLearningRateFinder(pl.callbacks.LearningRateFinder):
    def __init__(self, milestones, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.milestones = milestones

    def on_fit_start(self, *args, **kwargs):
        return

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch in self.milestones or trainer.current_epoch == 0:
            self.lr_find(trainer, pl_module)


# ---------------------------------------------------------------------------
# Stratified batch sampler
# ---------------------------------------------------------------------------

class StratifiedBatchSampler:
    """Stratified batch sampling — same class representation in every batch."""

    def __init__(self, y, batch_size, shuffle=True, random_state=None):
        if torch.is_tensor(y):
            y = y.cpu().numpy()
        assert len(y.shape) == 1, "label array must be 1D"
        n_batches = int(len(y) / batch_size)
        assert n_batches >= 1, "number of batches must be at least 1"
        self.skf = StratifiedKFold(n_splits=n_batches, shuffle=shuffle) if n_batches >= 2 else None
        self.X = torch.randn(len(y), 1).numpy()
        self.y = y
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.random_state = random_state

    def __iter__(self):
        if self.shuffle and self.skf is not None:
            self.skf.random_state = torch.randint(0, int(1e8), size=()).item()
        if self.skf is not None:
            for _, test_idx in self.skf.split(self.X, self.y):
                yield test_idx
        else:
            a_list = torch.arange(len(self.y)).tolist()
            if self.shuffle:
                random.shuffle(a_list)
            yield a_list

    def __len__(self):
        return len(self.y) // self.batch_size


# ---------------------------------------------------------------------------
# Lightning survival model
# ---------------------------------------------------------------------------

class LitSurvivalModel(pl.LightningModule):
    def __init__(
        self,
        encoder,
        input_dim,
        lr=1e-4,
        alpha=0.5,
        wd=1e-2,
        dropout=0.5,
        freeze_encoder=False,
        decoder=None,
        max_iters=20000,
        warm_up=False,
    ):
        """
        Args:
            encoder       : nn.Module — extracts latent codes from input signals
            input_dim     : int — latent feature dim fed into the risk-prediction head
            lr            : float — learning rate
            alpha         : float — trade-off weight: alpha * surv_loss + (1-alpha) * recon_loss
            wd            : float — weight decay
            dropout       : float — dropout rate in the risk-prediction head
            freeze_encoder: bool  — freeze encoder weights during fine-tuning
            decoder       : nn.Module | None — if provided, reconstruction loss is added
            max_iters     : int   — total optimisation steps (used by cosine scheduler)
            warm_up       : bool  — use cosine schedule with warm-up
        """
        super().__init__()
        self.save_hyperparameters(ignore=["encoder", "decoder", "freeze_encoder"])
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = freeze_encoder
        self.lr_scheduler = None
        self.warm_up = warm_up

        if self.freeze_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Risk-prediction head: 4 outputs (HF, MI, AF, SCD)
        self.downsteam_net = BenchmarkClassifier(
            input_dim,
            hidden_size=3,
            output_size=4,
            batchwise_dropout=True,
            dropout_rate=dropout,
        )

        # ---- test accumulators ----
        self.test_score_list = []
        self.y_status_list = []
        self.y_duration_list = []
        self.c_index = 0

        # ---- validation accumulators ----
        self.validation_score_list = []
        self.y_status_val_list = []
        self.y_duration_val_list = []
        self.c_index_val = 0

    # ------------------------------------------------------------------
    def forward(self, x, mask=None):
        latent_code = self.encoder(x, mask)
        self.latent_code = latent_code
        log_risk_score = self.downsteam_net(latent_code)
        if self.decoder is not None:
            recon_signal = self.decoder(latent_code)
            return [log_risk_score, recon_signal]
        return [log_risk_score]

    # ------------------------------------------------------------------
    def run_batch(self, batch, batch_idx, stage="train"):
        x = batch[0]

        # ----------------------------------------------------------------
        # y layout (6 columns):
        #   cols 0-3  → binary event indicators for HF, MI, AF, SCD
        #   col  4    → shared follow-up duration
        #   col  5    → EID (participant identifier, not used in loss)
        # ----------------------------------------------------------------
        y        = batch[1][:, 0:4].float()    # shape (B, 4)
        duration = batch[1][:, 4].float()      # shape (B,)
        # eid    = batch[1][:, 5]              # kept for reference

        if stage != "train":
            self.training = False
        else:
            self.training = True
            x, mask = batch_lead_mask(x, same_mask_per_batch=True)

        mask = None  # override: no mask at inference / when not doing lead-masking

        if self.decoder is not None:
            y_hat, recon_signal = self(x, mask=mask)

            surv_loss = sum(cox_loss(y_hat[:, i], y[:, i], duration) for i in range(4))
            self.log(f"{stage}/survival_loss", surv_loss, prog_bar=True)

            mse_loss = F.mse_loss(recon_signal, x)
            self.log(f"{stage}/mse_loss", mse_loss, prog_bar=True)

            loss = self.hparams.alpha * surv_loss + (1 - self.hparams.alpha) * mse_loss
        else:
            y_hat = self(x, mask=mask)[0]

            surv_loss = sum(cox_loss(y_hat[:, i], y[:, i], duration) for i in range(4))
            loss = surv_loss
            self.log(f"{stage}/survival_loss", surv_loss, prog_bar=True)

        if batch_idx == 0 and stage == "train":
            print(f"\n--- Epoch {self.current_epoch} Risk Scores (mean) ---")
            print(f"  HF  risk : {y_hat[:, 0].mean().item():.4f}")
            print(f"  MI  risk : {y_hat[:, 1].mean().item():.4f}")
            print(f"  AF  risk : {y_hat[:, 2].mean().item():.4f}")
            print(f"  SCD risk : {y_hat[:, 3].mean().item():.4f}")
            print(f"----------------------------------------------")

        if "test" in stage:
            self.test_score_list.append(y_hat[:, 0:1])
            self.y_status_list.append(y[:, 0])
            self.y_duration_list.append(duration)

        if "val" in stage:
            self.validation_score_list.append(y_hat[:, 0:1])
            self.y_status_val_list.append(y[:, 0])
            self.y_duration_val_list.append(duration)

        self.log(f"{stage}_loss", loss, prog_bar=True)
        return loss

    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        return self.run_batch(batch, batch_idx, stage="train")

    def validation_step(self, batch, batch_idx):
        return self.run_batch(batch, batch_idx, stage="val")

    def test_step(self, batch, batch_idx):
        return self.run_batch(batch, batch_idx, stage="test")

    # ------------------------------------------------------------------
    def on_test_epoch_start(self):
        self.reset()

    def on_test_epoch_end(self):
        if self.test_score_list:
            pred_score = torch.cat(self.test_score_list, dim=0).squeeze(-1)
            y_status   = torch.cat(self.y_status_list,   dim=0)
            y_duration = torch.cat(self.y_duration_list, dim=0)
            c_index = concordance_index(
                y_duration.cpu().numpy(),
                -pred_score.detach().cpu().numpy(),
                y_status.cpu().numpy(),
            )
            self.log("c_index", c_index)
            self.c_index = c_index

    def on_validation_epoch_start(self):
        self.reset_val()

    def on_validation_epoch_end(self):
        if self.validation_score_list:
            pred_score = torch.cat(self.validation_score_list, dim=0).squeeze(-1)
            y_status   = torch.cat(self.y_status_val_list,     dim=0)
            y_duration = torch.cat(self.y_duration_val_list,   dim=0)
            c_index = concordance_index(
                y_duration.cpu().numpy(),
                -pred_score.detach().cpu().numpy(),
                y_status.cpu().numpy(),
            )
            self.log("val_c_index", c_index)
            self.c_index_val = c_index

    # ------------------------------------------------------------------
    def reset(self):
        self.test_score_list = []
        self.y_status_list = []
        self.y_duration_list = []

    def reset_val(self):
        self.validation_score_list = []
        self.y_status_val_list = []
        self.y_duration_val_list = []

    # ------------------------------------------------------------------
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.hparams.lr,
            weight_decay=self.hparams.wd,
        )
        if self.warm_up:
            self.lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=0.2 * self.hparams.max_iters,
                num_training_steps=self.hparams.max_iters,
            )
        else:
            self.lr_scheduler = None
        return optimizer

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def DL_single_run(
    x_train,
    y_train,
    model_name,
    latent_code_dim,
    batch_size,
    checkpoint_path="",
    logger=None,
    train_from_scratch=False,
    freeze_encoder=True,
    lr=1e-3,
    alpha=0.5,
    wd=1e-5,
    dropout=0.5,
    max_epochs=50,          # ← FIX: respected throughout; no longer overridden by get_model
    enable_checkpointing=True,
    warm_up=False,
    random_seed=42,
    test_only=False,
    test_checkpoint_path=None,
):
    x_inner_train, x_val, y_inner_train, y_val = train_test_split(
        x_train, y_train,
        test_size=0.2,
        random_state=random_seed,
        stratify=y_train[:, 0],     # stratify on HF event column
    )

    train_dataset = TensorDataset(
        torch.from_numpy(x_inner_train).float(),
        torch.from_numpy(y_inner_train).float(),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(x_val).float(),
        torch.from_numpy(y_val).float(),
    )

    g = torch.Generator()
    g.manual_seed(random_seed)

    batch_sampler = StratifiedBatchSampler(
        y_inner_train[:, 0], batch_size=batch_size, shuffle=True, random_state=random_seed
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=4,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        num_workers=4,
        worker_init_fn=seed_worker,
        generator=g,
        shuffle=False,
        drop_last=False,
    )

    # FIX: get_model no longer controls max_epochs — we use the caller's value
    encoder, decoder = get_model(
        model_name,
        checkpoint_path,
        train_from_scratch=train_from_scratch,
        freeze_encoder=freeze_encoder,
        time_steps=x_train.shape[-1],
        latent_code_dim=latent_code_dim,
    )

    max_iters = max_epochs * len(train_dataloader)
    survival_model = LitSurvivalModel(
        encoder=encoder,
        input_dim=latent_code_dim,
        decoder=decoder,
        lr=lr,
        alpha=alpha,
        wd=wd,
        dropout=dropout,
        freeze_encoder=freeze_encoder,
        max_iters=max_iters,
        warm_up=warm_up,
    )

    if not test_only:
        checkpoint_dir = os.path.join(logger.log_dir, "checkpoints")
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="{epoch:02d}-{val_c_index:.2f}",
            save_top_k=1,
            monitor="val_c_index",
            mode="max",
            save_last=True,
        )
        callbacks = [
            FineTuneLearningRateFinder(
                milestones=[],
                min_lr=1e-7,
                max_lr=1e-2,
                mode="exponential",
                early_stop_threshold=None,
            ),
            checkpoint_callback,
        ]
        trainer = pl.Trainer(
            accelerator="cpu",
            gradient_clip_val=100,
            devices=1,
            max_epochs=max_epochs,        # ← uses the passed-in value
            default_root_dir=logger.log_dir if logger is not None else os.getcwd(),
            enable_checkpointing=enable_checkpointing,
            logger=logger,
            callbacks=callbacks,
        )
        trainer.fit(
            survival_model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )
    else:
        survival_model.load_state_dict(torch.load(test_checkpoint_path))
        trainer = pl.Trainer(
            accelerator="cpu",
            gradient_clip_val=100,
            devices=1,
            max_epochs=max_epochs,
            default_root_dir=logger.log_dir if logger is not None else os.getcwd(),
            enable_checkpointing=False,
            logger=logger,
        )
        survival_model.eval()

    return trainer, survival_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataset(dataset_name, unit="month", ecg_max_length=608, x_path=None, y_path=None):
    """
    Returns
    -------
    x : ndarray, shape (N, 12, T)  — z-score-normalised ECG signals
    y : ndarray, shape (N, 6)      — [HF_status, MI_status, AF_status, SCD_status,
                                       duration, eid]
        All status columns are binary (0/1).
        Duration is in the requested unit + 1 (to avoid zero).
    """
    PROJECT_ROOT = Path(__file__).parents[2]
    print(PROJECT_ROOT)

    if x_path is not None and y_path is not None:
        x = np.load(x_path)
        y = np.load(y_path)
        print("Loaded signal and event data from supplied paths.")
    else:
        if dataset_name == "dummy":
            # ----------------------------------------------------------------
            # FIX: y now has 6 columns to match run_batch expectations:
            #   [HF_status, MI_status, AF_status, SCD_status, duration, eid]
            # ----------------------------------------------------------------
            n = 800
            x = np.random.randn(n, 12, ecg_max_length)
            y = np.zeros((n, 6))
            y[:, 0] = np.random.randint(0, 2, n)           # HF event
            y[:, 1] = np.random.randint(0, 2, n)           # MI event
            y[:, 2] = np.random.randint(0, 2, n)           # AF event
            y[:, 3] = np.random.randint(0, 2, n)           # SCD event
            y[:, 4] = np.random.randint(1, 100, n)         # duration (days, before conversion)
            y[:, 5] = np.arange(n)                         # eid
        elif dataset_name == "MI_with_HF_event":
            print("Loading MI_with_HF_event …")
            x_path = os.path.join(PROJECT_ROOT, "data/ukb/MI_to_HF_survival_data/ecg_data.npy")
            y_path = os.path.join(PROJECT_ROOT, "data/ukb/MI_to_HF_survival_data/y_status_duration.npy")
        elif dataset_name == "HYP_with_HF_event":
            print("Loading HYP_with_HF_event …")
            x_path = os.path.join(PROJECT_ROOT, "data/ukb/HYP_to_HF_survival_data/ecg_data.npy")
            y_path = os.path.join(PROJECT_ROOT, "data/ukb/HYP_to_HF_survival_data/y_status_duration.npy")
        else:
            raise NotImplementedError(f"Unknown dataset: {dataset_name}")

        if dataset_name != "dummy":
            assert os.path.exists(x_path), f"x_path not found: {x_path}"
            assert os.path.exists(y_path), f"y_path not found: {y_path}"
            print("Loading x, y from:", x_path, y_path)
            x = np.load(x_path)
            y = np.load(y_path)

    assert x.shape[0] == y.shape[0], (
        f"Sample count mismatch: x={x.shape[0]}, y={y.shape[0]}"
    )

    # Normalise ECG
    x = zscore(x, axis=-1)
    x = np.nan_to_num(x)

    assert ecg_max_length >= x.shape[-1], (
        f"ecg_max_length ({ecg_max_length}) < signal length ({x.shape[-1]})"
    )
    pad_num = (ecg_max_length - x.shape[-1]) // 2
    if pad_num > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad_num, pad_num)), "constant", constant_values=0)

    # Convert duration (column 4) from days to the requested unit
    if unit == "month":
        y[:, 4] /= 30.0
    elif unit == "year":
        y[:, 4] /= 365.0
    elif unit == "day":
        pass
    else:
        raise NotImplementedError(f"Unknown unit: {unit}")

    y[:, 4] += 1  # avoid zero duration (does not affect C-index)

    print("ECG shape :", x.shape)
    print("y shape   :", y.shape, " → [HF, MI, AF, SCD, duration, eid]")
    return x, y


def get_model(
    model_name,
    checkpoint_path="",
    train_from_scratch=False,
    freeze_encoder=False,
    time_steps=608,
    latent_code_dim=512,
):
    """
    Build encoder + decoder.
    FIX: no longer returns max_epochs — that is the caller's responsibility.

    Returns
    -------
    encoder : nn.Module
    decoder : nn.Module
    """
    if model_name == "ECG_attention":
        ecg_net = ECGAttentionAE(
            num_leads=12, time_steps=time_steps, z_dims=latent_code_dim,
            linear_out=latent_code_dim, downsample_factor=5, base_feature_dim=4,
            if_VAE=False, use_attention_pool=False, no_linear_in_E=True,
            apply_lead_mask=False, no_lead_attention=False, no_time_attention=False,
            apply_batchwise_dropout=True,
        )
    elif model_name == "ECG_attention_no_lead_attention":
        ecg_net = ECGAttentionAE(
            num_leads=12, time_steps=time_steps, z_dims=latent_code_dim,
            linear_out=latent_code_dim, downsample_factor=5, base_feature_dim=4,
            if_VAE=False, use_attention_pool=False, no_linear_in_E=True,
            apply_lead_mask=False, no_lead_attention=True, no_time_attention=False,
            apply_batchwise_dropout=True,
        )
    elif model_name == "ECG_attention_no_time_attention":
        ecg_net = ECGAttentionAE(
            num_leads=12, time_steps=time_steps, z_dims=latent_code_dim,
            linear_out=latent_code_dim, downsample_factor=5, base_feature_dim=4,
            if_VAE=False, use_attention_pool=False, no_linear_in_E=True,
            apply_lead_mask=False, no_lead_attention=False, no_time_attention=True,
            apply_batchwise_dropout=True,
        )
    elif model_name == "ECG_attention_no_lead_time_attention":
        ecg_net = ECGAttentionAE(
            num_leads=12, time_steps=time_steps, z_dims=latent_code_dim,
            linear_out=latent_code_dim, downsample_factor=5, base_feature_dim=4,
            if_VAE=False, use_attention_pool=False, no_linear_in_E=True,
            apply_lead_mask=False, no_lead_attention=True, no_time_attention=True,
            apply_batchwise_dropout=True,
        )
    elif model_name.startswith("Marcel"):
        ecg_net = ECGMarcelVAE(num_leads=12, time_steps=time_steps, z_dims=latent_code_dim)
    elif model_name.startswith("resnet1d101"):
        ecg_net = ECGAE(
            encoder_type="resnet1d101", in_channels=12, ECG_length=time_steps,
            decoder_type="attention_decoder", embedding_dim=latent_code_dim // 2,
            latent_code_dim=latent_code_dim, add_time=False, encoder_mha=False,
            apply_method="", decoder_outdim=12, apply_batchwise_dropout=True,
        )
    else:
        raise NotImplementedError(f"Unknown model: {model_name}")

    if train_from_scratch:
        assert not freeze_encoder, "Cannot freeze encoder when training from scratch."
    else:
        assert os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
        checkpoint = torch.load(checkpoint_path)["state_dict"]
        try:
            enc_params = {
                ".".join(k.split(".")[2:]): v
                for k, v in checkpoint.items() if k.startswith("network.encoder")
            }
            ecg_net.encoder.load_state_dict(enc_params)
            dec_params = {
                ".".join(k.split(".")[2:]): v
                for k, v in checkpoint.items() if k.startswith("network.decoder")
            }
            ecg_net.decoder.load_state_dict(dec_params)
        except Exception:
            enc_params = {
                ".".join(k.split(".")[1:]): v
                for k, v in checkpoint.items() if k.startswith("encoder")
            }
            ecg_net.encoder.load_state_dict(enc_params)
            dec_params = {
                ".".join(k.split(".")[1:]): v
                for k, v in checkpoint.items() if k.startswith("decoder")
            }
            ecg_net.decoder.load_state_dict(dec_params)

    return ecg_net.encoder, ecg_net.decoder   # FIX: no max_epochs returned


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="dummy")
    parser.add_argument("--unit", type=str, choices=["month", "year", "day"], default="month")
    parser.add_argument("--model_name", type=str, default="ECG_attention")
    parser.add_argument("--checkpoint_path", type=str,
                        default="./pretrained_weights/model/ECG2Text/checkpoint_best_loss-v2.ckpt")
    parser.add_argument("--latent_code_dim", type=int, default=512)
    parser.add_argument("--train_from_scratch", action="store_true", default=False)
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--warm_up", action="store_true")
    parser.add_argument("--search_hyperparam", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--n_folds", type=int, default=2)            # ← default changed to 2
    parser.add_argument("--max_epochs", type=int, default=50)        # ← default stays 50
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--test_checkpoint_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./result")
    parser.add_argument("--save_folder_name", type=str, default="test")
    parser.add_argument("--x_path", type=str, default=None)
    parser.add_argument("--y_path", type=str, default=None)
    parser.add_argument("--ecg_max_length", type=int, default=1000)
    args = parser.parse_args()

    x, y = get_dataset(
        args.dataset_name,
        unit=args.unit,
        x_path=args.x_path,
        y_path=args.y_path,
        ecg_max_length=args.ecg_max_length,
    )

    model_name       = args.model_name
    checkpoint_path  = args.checkpoint_path
    latent_code_dim  = args.latent_code_dim
    output_dir       = args.output_dir
    save_folder_name = args.save_folder_name

    model_dir = (
        f"{output_dir}/train_survival_net_{args.dataset_name}_{args.alpha}"
        f"/{model_name}_{latent_code_dim}/{save_folder_name}"
    )
    log_dir = f"{model_dir}/log"
    os.makedirs(model_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def run_nested_cv(x, y, n_folds, random_seed, args):
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        val_c_index_list = []
        y_status_list = y[:, 0]

        for cval, (train_indices, test_indices) in enumerate(kf.split(x, y_status_list)):
            x_train, y_train = x[train_indices], y[train_indices]
            x_test,  y_test  = x[test_indices],  y[test_indices]

            cval_dir = f"{model_dir}/{random_seed}/cval_{cval}"
            os.makedirs(cval_dir, exist_ok=True)

            tb_logger = TensorBoardLogger(
                log_dir, name=f"{random_seed}/cval_{cval}", version=""
            )

            trainer, survival_model = DL_single_run(
                x_train, y_train,
                model_name=model_name,
                checkpoint_path=checkpoint_path,
                lr=args.lr,
                alpha=args.alpha,
                wd=args.wd,
                batch_size=args.batch_size,
                dropout=args.dropout,
                train_from_scratch=args.train_from_scratch,
                logger=tb_logger,
                freeze_encoder=args.freeze_encoder,
                random_seed=random_seed,
                latent_code_dim=args.latent_code_dim,
                warm_up=args.warm_up,
                max_epochs=args.max_epochs,   # ← FIX: passed through correctly
            )

            test_dataset = TensorDataset(
                torch.from_numpy(x_test).float(),
                torch.from_numpy(y_test).float(),
            )
            test_dataloader = DataLoader(
                test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False
            )

            survival_model.eval()
            test_summary = trainer.test(survival_model, test_dataloader, ckpt_path="best")
            print("C-index:", survival_model.c_index)

            torch.save(
                survival_model.state_dict(),
                f"{cval_dir}/best_model_c_index_{np.round(survival_model.c_index, 4)}"
                f"_lr_{survival_model.hparams.lr}.pth",
            )

            suffix = "_with_hyperparam_search" if args.search_hyperparam else ""
            pd.DataFrame(test_summary).to_csv(f"{cval_dir}/test_summary{suffix}.csv")
            val_c_index_list.append(survival_model.c_index)

        mean_cval = np.mean(val_c_index_list)
        std_cval  = np.std(val_c_index_list)
        print(f"Mean C-index: {mean_cval:.4f}  ±  {std_cval:.4f}")

        val_c_index_list.extend([mean_cval, std_cval])
        suffix = "_with_hyperparam_search" if args.search_hyperparam else ""
        pd.DataFrame(val_c_index_list).to_csv(
            f"{model_dir}/{random_seed}/c_index_mean_val{suffix}.csv"
        )
        return mean_cval, std_cval

    # ------------------------------------------------------------------
    # Seed strategy:
    #   n_folds > 2  → single seed (2023) to keep runtime manageable
    #   n_folds <= 2 → sweep all 5 seeds for more robust estimate
    # ------------------------------------------------------------------
    seed_list = [42, 2021, 2022, 2023, 2024]
    if args.n_folds > 2:
        seed_list = [2023]

    mean_cval_list, std_cval_list = [], []
    for random_seed in seed_list:
        pl.seed_everything(random_seed)
        mean_cval, std_cval = run_nested_cv(
            x, y, n_folds=args.n_folds, random_seed=random_seed, args=args
        )
        mean_cval_list.append(mean_cval)
        std_cval_list.append(std_cval)

    print(f"\nModel: {args.model_name}")
    print(f"Estimated C-index (mean over seeds): {np.mean(mean_cval_list):.4f}")
    print(f"Estimated C-index (std  over seeds): {np.mean(std_cval_list):.4f}")

    mean_cval_list.append(np.mean(mean_cval_list))
    std_cval_list.append(np.mean(std_cval_list))
    seed_list_labels = seed_list + ["AVG"]

    df = pd.DataFrame({"seed": seed_list_labels,
                       "mean_c_index": mean_cval_list,
                       "std_c_index": std_cval_list})
    suffix = "_with_hyperparam_search" if args.search_hyperparam else ""
    df.to_csv(f"{model_dir}/mean_c_index_for_different_seeds{suffix}.csv", index=False)
    print("Done. Results saved to", model_dir)