"""Trace short Roman-script inputs through IndicLID's first stage (issue #4).

Run with the path to the v1.0 FTR .bin file. Only fasttext is needed.
A BERT route is a referral, not the final language prediction.
"""

import argparse

import fasttext


def diagnose(model, threshold):
    samples = ["Hi kya hal hai aapka", "Hi how are you"]
    texts = [variant for text in samples for variant in (text, text.lower(), text + "?")]
    labels, scores = model.predict(texts)
    for text, label, score in zip(texts, labels, scores):
        route = "FTR" if score[0] > threshold else "BERT"
        language = label[0].removeprefix("__label__")
        print(f"{text!r}: {language} {score[0]:.4f} -> {route}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Path to indiclid-ftr/model_baseline_roman.bin")
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()
    diagnose(fasttext.load_model(args.model), args.threshold)
