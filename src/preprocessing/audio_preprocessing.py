import numpy as np
import librosa
import torch


class AudioPreprocessor:
    def __init__(self, sample_rate: int = 16000, duration_sec: float = 3.0, n_mfcc: int = 40):
        self.sample_rate = sample_rate
        self.target_length = int(sample_rate * duration_sec)
        self.n_mfcc = n_mfcc

    def load_and_clean(self, audio_input) -> np.ndarray:
        """
        Accepte un chemin de fichier (str) ou un tableau numpy brut (micro).
        Retourne un signal 1D normalisé de longueur fixe (target_length).
        """
        if isinstance(audio_input, str):
            y, _ = librosa.load(audio_input, sr=self.sample_rate, mono=True)
        else:
            y = np.asarray(audio_input, dtype=np.float32)

        # Suppression des silences inutiles
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) == 0:
            return np.zeros(self.target_length, dtype=np.float32)

        # Normalisation d'amplitude [-1, 1]
        max_val = np.max(np.abs(y_trimmed))
        if max_val > 0:
            y_trimmed = y_trimmed / max_val

        # Padding ou troncature à la durée exacte
        if len(y_trimmed) < self.target_length:
            pad_width = self.target_length - len(y_trimmed)
            y_fixed = np.pad(y_trimmed, (0, pad_width), mode="constant")
        else:
            y_fixed = y_trimmed[:self.target_length]

        return y_fixed.astype(np.float32)

    def to_tensor(self, audio_input) -> torch.Tensor:
        waveform = self.load_and_clean(audio_input)
        return torch.from_numpy(waveform)

    def extract_mfcc_summary(self, audio_input) -> np.ndarray:
        """
        Extrait un vecteur statistique (moyenne + écart-type des MFCC)
        pour les modèles classiques de référence (SVM / Random Forest).
        """
        waveform = self.load_and_clean(audio_input)
        mfcc = librosa.feature.mfcc(y=waveform, sr=self.sample_rate, n_mfcc=self.n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        return np.concatenate([mfcc_mean, mfcc_std])