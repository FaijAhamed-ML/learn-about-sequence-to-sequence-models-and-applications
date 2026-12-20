# 🔁 Learn About Sequence-to-Sequence Models and Applications

A hands-on PyTorch notebook where I learned how **Sequence-to-Sequence (Seq2Seq)** models work by building an **English → German translator** from scratch using an **LSTM Encoder–Decoder** architecture.

---

## 📌 What is Seq2Seq?

A Seq2Seq model reads an input sequence and generates a different output sequence, possibly of a different length. It is built from two parts:

- **Encoder**: reads the source sentence and compresses it into a context (the final hidden and cell states).
- **Decoder**: starts from that context and generates the target sentence one token at a time.

Common applications include machine translation, text summarization, chatbots, speech recognition and code generation.

---

## 🧠 What I Built

| Step | Description |
|------|-------------|
| 1. Data | Small English–German sentence pairs (`hello → Hallo`, `thank you → danke`, ...) |
| 2. Vocabulary | Word-to-index vocabularies with special tokens `<PAD>`, `<SOS>`, `<EOS>`, `<UNK>` |
| 3. Tokenization | Add `<SOS>`/`<EOS>` and pad every sentence to a fixed length |
| 4. Dataset | Custom `Dataset` and `DataLoader` (batch size 2) |
| 5. Encoder | `Embedding` → 2-layer `LSTM`, returns hidden and cell states |
| 6. Decoder | `Embedding` → 2-layer `LSTM` → `Linear`, predicts one token per step |
| 7. Seq2Seq | Connects encoder and decoder, trained with **teacher forcing** (ratio 0.5) |
| 8. Training | Adam optimizer, CrossEntropyLoss (ignoring `<PAD>`), 20 epochs |
| 9. Inference | Greedy decoding until `<EOS>` is produced |

### ⚙️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Embedding dimension | 64 |
| Hidden dimension | 128 |
| LSTM layers | 2 |
| Learning rate | 0.001 |
| Epochs | 20 |
| Batch size | 2 |

---

## 📉 Training Result

Training loss dropped steadily from **2.6559** (epoch 1) to **0.3857** (epoch 20).

Test translation:

```
Input  : good night
Output : gute Nacht
```

> The dataset is tiny and only meant for learning, so the model is not expected to generalize. The goal was to understand the full Seq2Seq pipeline end to end.

---

## 🔑 Key Concepts Covered

- Encoder–Decoder architecture
- LSTM hidden and cell states as the context vector
- Special tokens (`<SOS>`, `<EOS>`, `<PAD>`, `<UNK>`)
- Padding and masking the loss with `ignore_index`
- Teacher forcing vs. using the model's own predictions
- Greedy decoding for inference

---

## 🛠️ Tech Stack

- Python
- PyTorch
- NumPy
- Jupyter Notebook

---

## 📂 Repository Structure

```
├── learn_sequence to sequence modeling.ipynb   # Full implementation
└── README.md
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/FaijAhamed-ML/learn-about-sequence-to-sequence-models-and-applications.git
cd learn-about-sequence-to-sequence-models-and-applications

# 2. Install dependencies
pip install torch numpy jupyter

# 3. Open the notebook
jupyter notebook "learn_sequence to sequence modeling.ipynb"
```

A GPU is optional; the notebook automatically uses CUDA if available.

---

## 🚀 Next Steps

- Train on a larger parallel corpus
- Add an **attention mechanism**
- Try **GRU** encoders/decoders and **beam search**
- Move on to **Transformers**

---

## 👤 Author

**Faij Ahamed**
GitHub: [FaijAhamed-ML](https://github.com/FaijAhamed-ML)

⭐ If you found this useful, consider giving the repo a star!
