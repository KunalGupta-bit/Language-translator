from flask import Flask, render_template, request
from transformers import MarianMTModel, MarianTokenizer

app = Flask(__name__)

# Load model and tokenizer
model_name = "Helsinki-NLP/opus-mt-en-hi"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)


def translate(text):
    if not text.strip():
        return ""

    # Tokenize input text
    inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True)

    # Generate translation
    translated_tokens = model.generate(**inputs)

    # Decode tokens
    translated_text = tokenizer.batch_decode(
        translated_tokens, skip_special_tokens=True
    )

    return translated_text[0]


@app.route("/", methods=["GET", "POST"])
def home():
    translated_text = ""

    if request.method == "POST":
        text = request.form.get("text", "")
        translated_text = translate(text)

    return render_template("index.html", translated_text=translated_text)


if __name__ == "__main__":
    app.run(debug=True)