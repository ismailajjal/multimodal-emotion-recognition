import os
import glob
import argparse
import yaml
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

with open("config/config.yaml", "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

LABEL2ID = CONFIG["labels"]["label2id"]

RAVDESS_MAP = {
    "01": "neutral",
    "02": "neutral",
    "03": "joy",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

CREMAD_MAP = {
    "NEU": "neutral",
    "HAP": "joy",
    "SAD": "sadness",
    "ANG": "anger",
    "FEA": "fear",
    "DIS": "disgust",
}

MELD_MAP = {
    "neutral": "neutral",
    "joy": "joy",
    "sadness": "sadness",
    "anger": "anger",
    "fear": "fear",
    "disgust": "disgust",
    "surprise": "surprise",
}


def parse_ravdess(ravdess_dir: str) -> pd.DataFrame:
    if not ravdess_dir or not os.path.exists(ravdess_dir):
        return pd.DataFrame()
    records = []
    for filepath in glob.glob(os.path.join(ravdess_dir, "**", "*.wav"), recursive=True):
        filename = os.path.basename(filepath)
        parts = filename.split(".")[0].split("-")
        if len(parts) != 7 or parts[0] != "03":
            continue
        emotion = RAVDESS_MAP.get(parts[2])
        actor_id = f"ravdess_{parts[6]}"
        if emotion in LABEL2ID:
            video_name = "01-" + "-".join(parts[1:]) + ".mp4"
            video_path = os.path.join(os.path.dirname(filepath), video_name)
            records.append({
                "dataset": "RAVDESS",
                "speaker_id": actor_id,
                "audio_path": filepath,
                "video_path": video_path if os.path.exists(video_path) else "",
                "text": "",
                "emotion": emotion,
                "label": LABEL2ID[emotion],
            })
    return pd.DataFrame(records)


def parse_cremad(cremad_dir: str) -> pd.DataFrame:
    if not cremad_dir or not os.path.exists(cremad_dir):
        return pd.DataFrame()
    records = []
    for filepath in glob.glob(os.path.join(cremad_dir, "**", "*.wav"), recursive=True):
        filename = os.path.basename(filepath)
        parts = filename.split(".")[0].split("_")
        if len(parts) < 3:
            continue
        actor_id = f"cremad_{parts[0]}"
        emotion = CREMAD_MAP.get(parts[2])
        if emotion in LABEL2ID:
            records.append({
                "dataset": "CREMA-D",
                "speaker_id": actor_id,
                "audio_path": filepath,
                "video_path": "",
                "text": "",
                "emotion": emotion,
                "label": LABEL2ID[emotion],
            })
    return pd.DataFrame(records)


def parse_meld_split(csv_path: str, video_folder: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df_raw = pd.read_csv(csv_path)
    records = []
    for _, row in df_raw.iterrows():
        raw_emo = str(row.get("Emotion", "")).lower().strip()
        emotion = MELD_MAP.get(raw_emo)
        if emotion not in LABEL2ID:
            continue
        dia_id = row["Dialogue_ID"]
        utt_id = row["Utterance_ID"]
        video_file = os.path.join(video_folder, f"dia{dia_id}_utt{utt_id}.mp4")
        records.append({
            "dataset": "MELD",
            "speaker_id": f"meld_{row.get('Speaker', 'unknown')}",
            "audio_path": video_file if os.path.exists(video_file) else "",
            "video_path": video_file if os.path.exists(video_file) else "",
            "text": str(row.get("Utterance", "")).strip(),
            "emotion": emotion,
            "label": LABEL2ID[emotion],
        })
    return pd.DataFrame(records)


def split_speaker_independent(df: pd.DataFrame, seed: int = 42):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    gss_train = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(df, df["label"], groups=df["speaker_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss_val.split(temp_df, temp_df["label"], groups=temp_df["speaker_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    return train_df, val_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construction des splits unifiés (Kaggle / Local)")
    parser.add_argument("--ravdess_dir", type=str, default="data/raw/RAVDESS")
    parser.add_argument("--cremad_dir", type=str, default="data/raw/CREMA-D")
    parser.add_argument("--meld_dir", type=str, default="data/raw/MELD")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seed = CONFIG["project"]["seed"]

    # 1. RAVDESS & CREMA-D (Split Speaker-Independent)
    df_av = pd.concat([parse_ravdess(args.ravdess_dir), parse_cremad(args.cremad_dir)], ignore_index=True)
    train_av, val_av, test_av = split_speaker_independent(df_av, seed=seed)

    # 2. MELD (Splits officiels conservés)
    train_meld = parse_meld_split(
        os.path.join(args.meld_dir, "train_sent_emo.csv"),
        os.path.join(args.meld_dir, "train_splits")
    )
    val_meld = parse_meld_split(
        os.path.join(args.meld_dir, "dev_sent_emo.csv"),
        os.path.join(args.meld_dir, "dev_splits_complete")
    )
    test_meld = parse_meld_split(
        os.path.join(args.meld_dir, "test_sent_emo.csv"),
        os.path.join(args.meld_dir, "output_repeated_splits_test")
    )

    # 3. Fusion des tables de métadonnées
    train_full = pd.concat([train_av, train_meld], ignore_index=True)
    val_full = pd.concat([val_av, val_meld], ignore_index=True)
    test_full = pd.concat([test_av, test_meld], ignore_index=True)

    train_full.to_csv(os.path.join(args.output_dir, "train.csv"), index=False)
    val_full.to_csv(os.path.join(args.output_dir, "val.csv"), index=False)
    test_full.to_csv(os.path.join(args.output_dir, "test.csv"), index=False)

    print(f"Génération terminée dans {args.output_dir} :")
    print(f"  - Train : {len(train_full)} échantillons")
    print(f"  - Val   : {len(val_full)} échantillons")
    print(f"  - Test  : {len(test_full)} échantillons")