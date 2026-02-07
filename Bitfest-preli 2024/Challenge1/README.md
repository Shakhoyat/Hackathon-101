# Challenge 1: Banglish to Bengali Transliteration

**BitFest 2025 Hackathon**

An NLP-powered system that transliterates Banglish (romanized Bengali) text into proper Bengali script using a fine-tuned mT5 model.

## Overview

This challenge involves building a machine learning model that can convert romanized Bengali (Banglish) text like "ami tomake bhalobashi" into proper Bengali script "আমি তোমাকে ভালোবাসি".

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│                 │     │                 │     │                 │
│  Banglish Text  │────▶│   mT5 Model     │────▶│  Bengali Text   │
│                 │     │  (Fine-tuned)   │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

**Model**: Google mT5-small (300M parameters)
- Multilingual T5 with native Bengali support
- Fine-tuned on transliteration pairs
- Beam search decoding for quality

## Project Structure

```
Challenge1/
├── notebooks/
│   └── train_banglish_to_bengali.ipynb   # Kaggle training notebook
├── app/
│   └── main.py                           # FastAPI inference server
├── data/
│   └── sample_transliteration.csv        # Sample training data
├── tests/
│   └── test_api.py                       # API tests
├── model/                                # Trained model (after download)
├── Dockerfile
├── requirements.txt
└── README.md
```

## Training (on Kaggle)

### Setup
1. Go to [Kaggle](https://kaggle.com) and create new notebook
2. Upload `notebooks/train_banglish_to_bengali.ipynb`
3. Enable **GPU**: Settings → Accelerator → GPU T4 x2
4. Run all cells

### Dataset
Uses [SKNahin/bengali-transliteration-data](https://huggingface.co/datasets/SKNahin/bengali-transliteration-data) from HuggingFace, or upload your own CSV with columns:
- `banglish`: Romanized Bengali text
- `bengali`: Native Bengali script

### Training Parameters
- Epochs: 5
- Batch size: 16
- Learning rate: 3e-4
- Mixed precision (FP16)
- Early stopping (patience: 3)

### Expected Results
- BLEU Score: 70-85
- Training time: ~2-3 hours on T4 GPU

## Inference API

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Download trained model from Kaggle and extract to ./model/

# Run server
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

### Docker Setup

```bash
# Build
docker build -t banglish-transliterator .

# Run
docker run -p 8001:8001 -v ./model:/app/model banglish-transliterator
```

### API Documentation

Access Swagger UI at: http://localhost:8001/docs

## API Endpoints

### 1. Transliterate Single Text

**POST** `/transliterate`

Request:
```json
{
  "text": "ami tomake bhalobashi",
  "num_beams": 5
}
```

Response:
```json
{
  "input": "ami tomake bhalobashi",
  "output": "আমি তোমাকে ভালোবাসি"
}
```

### 2. Batch Transliteration

**POST** `/transliterate/batch`

Request:
```json
{
  "texts": [
    "ami tomake bhalobashi",
    "tumi kemon acho",
    "bangladesh amar desh"
  ],
  "num_beams": 5
}
```

Response:
```json
{
  "results": [
    {"input": "ami tomake bhalobashi", "output": "আমি তোমাকে ভালোবাসি"},
    {"input": "tumi kemon acho", "output": "তুমি কেমন আছো"},
    {"input": "bangladesh amar desh", "output": "বাংলাদেশ আমার দেশ"}
  ],
  "count": 3
}
```

### 3. Health Check

**GET** `/health`

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda"
}
```

### 4. Examples

**GET** `/examples`

Returns sample transliteration pairs.

## Testing

```bash
# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=app
```

## Sample Transliterations

| Banglish | Bengali |
|----------|---------|
| ami tomake bhalobashi | আমি তোমাকে ভালোবাসি |
| tumi kemon acho | তুমি কেমন আছো |
| amar naam Rahim | আমার নাম রহিম |
| bangladesh amar desh | বাংলাদেশ আমার দেশ |
| shubho noboborsho | শুভ নববর্ষ |
| aj akash onek sundor | আজ আকাশ অনেক সুন্দর |

## Technical Details

### Model Choice: mT5-small

**Pros:**
- Pre-trained on 101 languages including Bengali
- Encoder-decoder architecture ideal for seq2seq tasks
- 300M parameters - fits on consumer GPU
- HuggingFace native support

**Alternatives Considered:**
- ByT5: Character-level, but slower
- BanglaT5: Bengali-specific, but larger
- Custom LSTM: Lower quality results

### Preprocessing

1. Add task prefix: `"transliterate Banglish to Bengali: "`
2. Tokenize with SentencePiece
3. Pad/truncate to max length (128)
4. Replace padding with -100 for loss masking

### Inference Optimization

- Beam search (5 beams default)
- Early stopping
- No-repeat n-gram (2)
- FP16 inference on GPU

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| MODEL_PATH | Path to trained model | ./model |
| HF_MODEL_ID | HuggingFace model ID (fallback) | google/mt5-small |

## Troubleshooting

### Model not found
- Download trained model from Kaggle output
- Extract to `./model/` directory
- Ensure `config.json`, `pytorch_model.bin`, `tokenizer.model` exist

### CUDA out of memory
- Reduce batch size
- Use CPU inference: set `CUDA_VISIBLE_DEVICES=""`

### Slow inference
- Enable GPU if available
- Reduce num_beams (3 instead of 5)
- Use batching for multiple texts

## License

MIT License - BitFest 2025
