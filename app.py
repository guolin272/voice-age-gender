"""Interaktive Demo fuer die KI-CON (Gradio).

Start:
    python app.py                 # lokal: http://127.0.0.1:7860 (Hauptmodell wav2vec 2.0)
    python app.py --model resnet  # Vergleichsmodell ResNet18 auf Log-Mel
    python app.py --share         # oeffentlicher HTTPS-Link -> Handy-Mikro per QR-Code
    python app.py --ssl cert.pem key.pem   # HTTPS im lokalen WLAN ohne Internet

Browser geben das Mikrofon nur ueber HTTPS (oder localhost) frei. Fuer
Handys braucht man daher --share oder --ssl.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config as C
from src.audio import normalize, waveform_to_logmel
from src.model import AgeGenderNet, load_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL: AgeGenderNet | None = None
DEMO_MODE = False
BACKEND = "wav2vec"          # "wav2vec" (Hauptmodell) oder "resnet" (Vergleich)
W2V = None                   # W2VFeaturizer
W2V_CLF = None               # dict mit LogReg fuer Alter und Geschlecht


def init_wav2vec(path: Path) -> None:
    """wav2vec 2.0 (eingefroren) + gespeicherte LogReg laden."""
    global W2V, W2V_CLF
    import joblib
    from src.w2v import W2VFeaturizer
    if not path.exists():
        raise SystemExit(f"{path} fehlt. Erst `python -m src.train_w2v` ausfuehren "
                         "oder mit `--model resnet` starten.")
    W2V_CLF = joblib.load(path)
    W2V = W2VFeaturizer(DEVICE, W2V_CLF["model_name"], W2V_CLF["layer"])
    print(f"wav2vec 2.0 geladen ({W2V_CLF['model_name']}, Schicht {W2V_CLF['layer']}) auf {DEVICE}")


def init_model(ckpt: Path) -> None:
    global MODEL, DEMO_MODE
    if ckpt.exists():
        MODEL = load_model(ckpt, DEVICE)
        print(f"Modell geladen: {ckpt}")
    else:
        # Noch kein trainiertes Modell -> untrainiertes Netz, damit man die
        # Oberflaeche und das Mikrofon schon testen kann.
        MODEL = AgeGenderNet(pretrained=False).to(DEVICE).eval()
        DEMO_MODE = True
        print(f"[WARNUNG] {ckpt} nicht gefunden -> DEMO-MODUS mit untrainiertem Modell")


def plot_spectrogram(spec: np.ndarray):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    t_max = spec.shape[1] * C.HOP_LENGTH / C.SAMPLE_RATE
    im = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, t_max, 0, C.N_MELS])
    ax.set_xlabel("Zeit [s]"); ax.set_ylabel("Mel-Band")
    ax.set_title("Dein Mel-Spektrogramm (das sieht das Modell)" if BACKEND == "resnet"
                 else "Dein Mel-Spektrogramm (wav2vec hoert das rohe Signal)")
    fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    return fig


def predict(audio):
    if audio is None:
        return None, None, None, "Bitte zuerst etwas einsprechen."
    sr, wave = audio
    wave = wave.astype(np.float32)
    if np.abs(wave).max() > 1.0:              # Gradio liefert int16 -> auf [-1, 1] skalieren
        wave /= 32768.0
    duration = len(wave) / sr
    if duration < 1.5:
        return None, None, None, "Aufnahme zu kurz, bitte mindestens 2 Sekunden sprechen."

    spec = waveform_to_logmel(wave, sr)                         # (F, T) in dB, fuer die Anzeige
    if BACKEND == "wav2vec":
        from src.w2v import clean_wave
        feat = W2V(clean_wave(wave, sr))[None, :]
        p_age = W2V_CLF["age"].predict_proba(feat)[0]
        p_gender = W2V_CLF["gender"].predict_proba(feat)[0]
    else:
        x = normalize(torch.from_numpy(spec)).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            la, lg = MODEL(x)
        p_age = torch.softmax(la, 1)[0].cpu().numpy()
        p_gender = torch.softmax(lg, 1)[0].cpu().numpy()

    age = {c: float(p) for c, p in zip(C.AGE_CLASSES, p_age)}
    gender = {c: float(p) for c, p in zip(C.GENDER_CLASSES, p_gender)}
    info = f"Aufnahme: {duration:.1f} s (verwendet werden die mittleren {C.CLIP_SECONDS:.0f} s)"
    if DEMO_MODE:
        info += "  |  ⚠️ DEMO-MODUS: Modell noch nicht trainiert, Ausgaben sind zufaellig."
    return plot_spectrogram(spec), age, gender, info


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice Age & Gender Estimation", delete_cache=(600, 600)) as demo:
        gr.Markdown(
            "# 🎙️ Wie alt klingt deine Stimme?\n"
            + ("Lies den Satz unten vor (ca. 4 Sekunden). Ein vortrainiertes Sprachmodell "
               "(**wav2vec 2.0**) beschreibt deine Stimme, eine logistische Regression schaetzt "
               "daraus deine **Altersgruppe** und dein **Geschlecht**. "
               if BACKEND == "wav2vec" else
               "Lies den Satz unten vor (ca. 4 Sekunden). Ein CNN (ResNet18) schaetzt aus dem "
               "Mel-Spektrogramm deine **Altersgruppe** und dein **Geschlecht**. ")
            + "Die Balken zeigen, wie sicher sich das Modell ist.\n\n"
            "> *\"Die Sonne scheint heute ueber dem Rhein und alle gehen spazieren.\"*\n\n"
            "Die App speichert keine Aufnahmen dauerhaft."
        )
        with gr.Row():
            audio = gr.Audio(sources=["microphone", "upload"], type="numpy",
                             label="Aufnahme")
        btn = gr.Button("Analysieren", variant="primary")
        info = gr.Markdown()
        spec_plot = gr.Plot(label="Mel-Spektrogramm")
        with gr.Row():
            age_out = gr.Label(num_top_classes=4, label="Altersgruppe")
            gender_out = gr.Label(num_top_classes=2, label="Geschlecht")
        gr.Markdown(
            "**Grenzen:** Trainiert auf deutschen Common-Voice-Aufnahmen mit selbst angegebenem "
            "Alter. Stimme ≠ Alter: Erkaeltung, Dialekt, Mikrofon und Raum beeinflussen das Ergebnis. "
            "Geschlecht ist im Datensatz nur binaer erfasst."
        )
        outputs = [spec_plot, age_out, gender_out, info]
        btn.click(predict, inputs=audio, outputs=outputs)
        audio.stop_recording(predict, inputs=audio, outputs=outputs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["wav2vec", "resnet"], default="wav2vec",
                    help="wav2vec = Hauptmodell, resnet = Vergleichsmodell")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="Standard: checkpoints/wav2vec_logreg.joblib bzw. resnet18_pretrained.pt")
    ap.add_argument("--share", action="store_true", help="oeffentlicher HTTPS-Link (gradio.live)")
    ap.add_argument("--ssl", nargs=2, metavar=("CERT", "KEY"), help="eigenes Zertifikat fuer HTTPS im LAN")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    global BACKEND
    BACKEND = args.model
    if BACKEND == "wav2vec":
        init_wav2vec(args.checkpoint or C.CHECKPOINT_DIR / "wav2vec_logreg.joblib")
    else:
        init_model(args.checkpoint or C.CHECKPOINT_DIR / "resnet18_pretrained.pt")
    kw = dict(server_port=args.port, share=args.share)
    if args.ssl:
        kw.update(server_name="0.0.0.0", ssl_certfile=args.ssl[0],
                  ssl_keyfile=args.ssl[1], ssl_verify=False)
    build_ui().launch(**kw)


if __name__ == "__main__":
    main()
