## define a dataset loader
import torch
from torch.utils.data import Dataset
import pandas as pd
import wfdb
import os
import numpy as np

import neurokit2 as nk
from sklearn.preprocessing import MultiLabelBinarizer
import ast
from multi_modal_heart.ECG.ecg_utils import get_median_wave_value, standardize_multi_lead_ecg, detect_r_peaks_from_multiple_lead,resample_ECG_signal, mask_signal, distort_multi_lead_signals
from multi_modal_heart.ECG.utils import get_age_group_code

class ECGDataset(Dataset):
    def __init__(self,
                 # ✅ CHANGED: Your exact PTB-XL dataset path
                 data_root = r"C:\Users\crsha\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\\",
                 # ✅ CHANGED: Your exact CSV path
                 label_csv_path = r"C:\Users\crsha\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptbxl_database.csv",
                       n_leads =12,
                       max_seq_len = 1024,
                       sampling_rate = 500,
                       augmentation = True,
                       use_median_wave= False,
                       data_proc_config={
                           "if_clean":False,
                           "reverse_avR":False,
                       },
                       data_aug_config={
                            "noise_frequency_list":[5,20,100,150,175],
                            "noise_amplitude_range":[0.,0.2],
                            "powerline_amplitude_range":[0.,0.05],
                            "artifacts_amplitude_range":[0.,0.3],
                            "artifacts_number_range":[0,3],
                            "powerline_frequency_list":[5,10],
                            "artifacts_frequency_list":[5,10],
                            "linear_drift_range":[0.,0.5],
                            "random_prob":0.5,
                            "if_mask_signal":False,
                            "mask_whole_lead_prob":0.1,
                            "lead_mask_prob":0.2,
                            "region_mask_prob":0.15,
                            "mask_length_range":[0.08, 0.18],
                            "mask_value":0.0,
                            "random_drop_half_prob":0.0
                       }
                       ):
        self.data_root = data_root

        # ✅ FIX 1: Load CSV first, then limit to 1000 samples
        self.label_csv_df = pd.read_csv(label_csv_path, index_col='ecg_id')

        # ✅ FIX 2: Parse diagnostic_superclass column from string to list
        self.label_csv_df['diagnostic_superclass'] = self.label_csv_df['diagnostic_superclass'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else []
        )

        # ✅ FIX 3: Keep only rows that have a diagnostic label
        self.label_csv_df = self.label_csv_df[
            self.label_csv_df['diagnostic_superclass'].apply(lambda x: len(x) > 0)
        ]

        # ✅ LIMIT to 1000 samples (so it runs fast)
        self.label_csv_df = self.label_csv_df[:1000]

        print(f"✅ Loaded {len(self.label_csv_df)} ECG records")

        self.use_median_wave = use_median_wave
        if self.use_median_wave:
            self.label_csv_df = self.label_csv_df[self.label_csv_df["median_exist"]]

        ## initialization:
        self.augmentation = augmentation
        self.pid = 0
        self.n_leads = n_leads
        self.max_seq_len = max_seq_len
        self.sampling_rate = sampling_rate
        self.data_proc_config = data_proc_config
        self.data_aug_config = data_aug_config

        ## get binarizer for class encoding
        mlb = MultiLabelBinarizer()
        result = mlb.fit_transform([["NORM", "MI", "HYP", "STTC", "CD"]])
        self.super_class_label_converter = mlb
        self.super_classes_labels = mlb.classes_

    def __len__(self):
        return len(self.label_csv_df)

    def get_age_code(self, idx):
        '''
        return a 9-dim one hot vector for age group
        '''
        age = self.label_csv_df.iloc[idx]["age"]
        age_code = get_age_group_code(age)
        age_code = torch.nn.functional.one_hot(torch.tensor(age_code), num_classes=9)
        return age_code

    def get_sex(self, idx):
        '''
        return sex code (0: male, 1: female, 0.5: unknown)
        '''
        sex = self.label_csv_df.iloc[idx]["sex"]
        if sex == 0 or sex == 1:
            sex_binary_code = torch.tensor(float(sex))
        else:
            sex_binary_code = torch.tensor(0.5)
        return sex_binary_code

    def get_raw_data(self, idx):
        '''
        get raw ECG data from the local file system
        return a 12*5000 numpy array if sampling rate is 500 Hz
        or 12*1000 numpy array if sampling rate is 100 Hz
        '''
        if self.use_median_wave:
            f = self.label_csv_df.iloc[idx]["filename_median"]
            try:
                recording, meta = wfdb.rdsamp(os.path.join(self.data_root, f))
                if recording.shape[1] != 12:
                    raise ValueError(f"{f} lead missing")
            except Exception as e:
                raise FileNotFoundError(f"{f} file not found: {e}")
        else:
            if self.sampling_rate == 500:
                # ✅ FIX 4: use os.path.join for Windows compatibility
                f = self.label_csv_df.iloc[idx]["filename_hr"]
                recording, meta = wfdb.rdsamp(os.path.join(self.data_root, f))
            elif self.sampling_rate == 100:
                f = self.label_csv_df.iloc[idx]["filename_lr"]
                recording, meta = wfdb.rdsamp(os.path.join(self.data_root, f))
            else:
                raise ValueError("sampling rate should be 500 or 100")

        ## transpose the recording to 12*5000
        original_recording = recording.T
        current_sampling_rate = meta["fs"]
        if current_sampling_rate != self.sampling_rate:
            original_recording = resample_ECG_signal(original_recording, current_sampling_rate, self.sampling_rate)
        return original_recording

    def __getitem__(self, idx):
        self.pid = idx
        original_recording = self.get_raw_data(idx)
        reference_sample = self.preprocess_data(original_recording, if_clean=True)

        ## add data augmentation:
        if self.augmentation:
            augmented_signals, mask = self.augment_data(original_recording)
        else:
            augmented_signals = original_recording
            mask = np.ones_like(original_recording)

        input_sample = self.preprocess_data(augmented_signals)  # 12*5000

        signal_length = input_sample.shape[1]

        if self.max_seq_len * 2 < signal_length:
            start_pos = np.random.randint(0, signal_length - self.max_seq_len * 2)
            current_seq = input_sample[:, start_pos:start_pos + self.max_seq_len]
            cleaned_seq = reference_sample[:, start_pos:start_pos + self.max_seq_len]
            mask_seq = mask[:, start_pos:start_pos + self.max_seq_len]
            next_seq = reference_sample[:, start_pos + self.max_seq_len:start_pos + 2 * self.max_seq_len]
        elif self.max_seq_len * 2 > signal_length and self.max_seq_len < signal_length:
            start_pos = np.random.randint(0, signal_length - self.max_seq_len)
            current_seq = input_sample[:, start_pos:start_pos + self.max_seq_len]
            cleaned_seq = reference_sample[:, start_pos:start_pos + self.max_seq_len]
            mask_seq = mask[:, start_pos:start_pos + self.max_seq_len]
            next_seq = None
        else:
            current_seq = np.zeros((input_sample.shape[0], self.max_seq_len))
            width = (self.max_seq_len - signal_length) // 2
            current_seq[:, width:width + signal_length] = input_sample

            cleaned_seq = np.zeros((input_sample.shape[0], self.max_seq_len))
            cleaned_seq[:, width:width + signal_length] = reference_sample

            mask_seq = np.zeros((input_sample.shape[0], self.max_seq_len))
            mask_seq[:, width:width + signal_length] = mask
            next_seq = None

        ## lead selection:
        if self.n_leads < 12:
            if self.n_leads == 8:
                current_seq = current_seq[[0, 1, 6, 7, 8, 9, 10, 11]]
                cleaned_seq = cleaned_seq[[0, 1, 6, 7, 8, 9, 10, 11]]
                mask_seq = mask_seq[[0, 1, 6, 7, 8, 9, 10, 11]]
            else:
                raise NotImplementedError("n_leads should be 8 or 12")
        elif self.n_leads == 12:
            pass
        else:
            raise ValueError("n_leads should be less than 12")

        sample = torch.from_numpy(np.array(current_seq)).float()
        cleaned_sample = torch.from_numpy(np.array(cleaned_seq)).float()
        mask_sample = torch.from_numpy(np.array(mask_seq)).float()

        super_class, super_class_encoding = self.get_superclass_label(idx)
        super_class_encoding = torch.from_numpy(np.array(super_class_encoding)).long()

        if next_seq is not None:
            next_sample = torch.from_numpy(np.array(next_seq)).float()
            data_dict = {
                "id": idx,
                "input_seq": sample,
                "cleaned_seq": cleaned_sample,
                "mask": mask_sample,
                "next_seq": next_sample,
                "super_class_encoding": super_class_encoding
            }
        else:
            data_dict = {
                "id": idx,
                "input_seq": sample,
                "cleaned_seq": cleaned_sample,
                "mask": mask_sample,
                "super_class_encoding": super_class_encoding
            }

        row = self.label_csv_df.iloc[idx]

        if "ecg_id" in self.label_csv_df.columns:
            ecg_Id = row["ecg_id"]
            data_dict["ecg_id"] = ecg_Id

        if "report" in self.label_csv_df.columns:
            report = row["report"]
            data_dict["report"] = report

        return data_dict

    def get_superclass_label(self, idx):
        if idx is None:
            idx = self.pid
        row = self.label_csv_df.iloc[idx]
        class_strings = row["diagnostic_superclass"]
        # ✅ FIX 5: safely handle already-parsed lists
        if isinstance(class_strings, str):
            class_strings = ast.literal_eval(class_strings)
        if not isinstance(class_strings, list):
            class_strings = []
        super_class_encoding = self.super_class_label_converter.transform([class_strings])[0]
        super_class_encoding = np.array(list(super_class_encoding)).astype(np.int32)
        return class_strings, super_class_encoding

    def preprocess_data(self, recording, if_clean=None):
        '''
        perform basic preprocessing: bandpass filtering + z-score standardization
        '''
        assert self.data_proc_config is not None, "data_proc_config should be specified"
        if if_clean is None:
            if_clean = self.data_proc_config["if_clean"]
        if abs(np.sum(recording) - 0) < 1e-5:
            return recording
        recording = standardize_multi_lead_ecg(recording, sampling_rate=self.sampling_rate, if_clean=if_clean)
        return recording

    def augment_data(self, recording):
        '''
        augment ECG data with noise, powerline interference, artifacts, etc.
        '''
        assert self.data_aug_config is not None, "data_aug_config should be specified"
        noise_frequency_list = self.data_aug_config["noise_frequency_list"]
        noise_amplitude = np.random.random() * (self.data_aug_config["noise_amplitude_range"][1] - self.data_aug_config["noise_amplitude_range"][0]) + self.data_aug_config["noise_amplitude_range"][0]
        powerline_amplitude = np.random.random() * (self.data_aug_config["powerline_amplitude_range"][1] - self.data_aug_config["powerline_amplitude_range"][0]) + self.data_aug_config["powerline_amplitude_range"][0]
        powerline_frequency = np.random.choice(self.data_aug_config["powerline_frequency_list"])
        artifacts_amplitude = np.random.random() * (self.data_aug_config["artifacts_amplitude_range"][1] - self.data_aug_config["artifacts_amplitude_range"][0]) + self.data_aug_config["artifacts_amplitude_range"][0]
        artifacts_number = np.random.randint(self.data_aug_config["artifacts_number_range"][0], self.data_aug_config["artifacts_number_range"][1] + 1)
        linear_drift = np.random.random() * (self.data_aug_config["linear_drift_range"][1] - self.data_aug_config["linear_drift_range"][0]) + self.data_aug_config["linear_drift_range"][0]
        random_prob = self.data_aug_config["random_prob"]
        artifacts_frequency_list = self.data_aug_config["artifacts_frequency_list"]
        artifacts_frequency = np.random.choice(artifacts_frequency_list)

        distorted_recording = recording.copy()
        distorted_recording = distort_multi_lead_signals(
            distorted_recording, self.sampling_rate,
            noise_frequency=noise_frequency_list,
            noise_amplitude=noise_amplitude,
            powerline_amplitude=powerline_amplitude,
            powerline_frequency=powerline_frequency,
            artifacts_amplitude=artifacts_amplitude,
            artifacts_number=artifacts_number,
            linear_drift=linear_drift,
            random_prob=random_prob,
            artifacts_frequency=artifacts_frequency
        )

        if_mask_signal = self.data_aug_config["if_mask_signal"]

        if if_mask_signal:
            random_drop_half_prob = self.data_aug_config.get("random_drop_half_prob", 0.0)
            region_mask_prob = self.data_aug_config["region_mask_prob"]
            lead_mask_prob = self.data_aug_config["lead_mask_prob"]
            mask_whole_lead_prob = self.data_aug_config["mask_whole_lead_prob"]
            mask_length_range_start = self.data_aug_config["mask_length_range"][0]
            mask_length_range_end = self.data_aug_config["mask_length_range"][1]

            if not abs(region_mask_prob - 0.0) < 1e-5:
                critical_points = detect_r_peaks_from_multiple_lead(
                    recording, self.sampling_rate, method="promac", use_lead_index=1
                )
            else:
                critical_points = None

            masked_signals, mask = mask_signal(
                distorted_recording, critical_points,
                mask_whole_lead_prob=mask_whole_lead_prob,
                lead_mask_prob=lead_mask_prob,
                region_mask_prob=region_mask_prob,
                mask_length_range=[mask_length_range_start, mask_length_range_end],
                sampling_rate=self.sampling_rate,
                mask_value=0.0,
                random_drop_half_prob=random_drop_half_prob
            )
            augmented_signals = masked_signals
        else:
            augmented_signals = distorted_recording
            mask = np.ones_like(recording)

        return augmented_signals, mask