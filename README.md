# Natural Language Processing with Hugging Face Transformers

<p align="center">Generative AI Guided Project on Cognitive Class by IBM</p>

<div align="center">
  <img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python Badge">
  <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white" alt="PyTorch Badge">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace Badge">
</div>

---

## **Author Information**
* **Name:** Eril Sanjaya
* **Task:** Tugas 14 - NLP dengan Hugging Face Transformers

---

## **Part 1: Examples & custom sentences (TODOs)**

Setiap sub-bagian di bawah ini mendokumentasikan kode, hasil keluaran (*output*), dan analisis untuk setiap latihan mandiri yang dilakukan pada bagian contoh (*Examples*).

### **1. Contoh 1 - Sentiment Analysis (TODO 1)**
* **Kode Implementasi:**
  ```python
  classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
  classifier("I really love learning about new technologies!")
  ```
* **Hasil Keluaran (Output):**
  ```json
  [{"label": "POSITIVE", "score": 0.9997867941856384}]
  ```
* **Analisis & Insight:**
  Model secara akurat mendeteksi sentimen positif dari kalimat input dengan keyakinan sangat tinggi (99.98%). Hal ini karena penggunaan kata-kata bermakna positif yang eksplisit seperti *"really love"* dan *"new technologies"*, yang dengan mudah dipetakan oleh model dasar `distilbert-base-uncased` yang telah di-fine-tune pada dataset SST-2.

---

### **2. Contoh 2 - Topic Classification (TODO 2)**
* **Kode Implementasi:**
  ```python
  classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
  classifier(
      "I am planning a trip to Japan next winter to see the snow monkeys.",
      candidate_labels=["art", "education", "travel"],
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  {
    "sequence": "I am planning a trip to Japan next winter to see the snow monkeys.",
    "labels": ["travel", "art", "education"],
    "scores": [0.9701102375984192, 0.018793907016515732, 0.01109586376696825]
  }
  ```
* **Analisis & Insight:**
  Menggunakan model klasifikasi *zero-shot* `facebook/bart-large-mnli`, model berhasil mengidentifikasi bahwa topik kalimat tersebut berkaitan erat dengan kategori `"travel"` (97.01%). Pendekatan ini menunjukkan fleksibilitas luar biasa karena model mampu memetakan kalimat baru ke label kandidat tanpa memerlukan data pelatihan khusus (*fine-tuning*) untuk domain tersebut.

---

### **3. Contoh 3 & 3.5 - Text Generator & Masked Language Modeling**

#### **A. Text Generator (TODO 3)**
* **Kode Implementasi:**
  ```python
  generator = pipeline("text-generation", model="distilgpt2")
  generator(
      "Natural language processing is an exciting field of artificial intelligence that allows computers to",
      max_length=30,
      num_return_sequences=2,
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  [
    {"generated_text": "Natural language processing is an exciting field of artificial intelligence that allows computers to learn, analyze and interpret language even when they do not understand.\n\n\n\n\n"},
    {"generated_text": "Natural language processing is an exciting field of artificial intelligence that allows computers to learn from one another without ever having to learn from another.\n\n\n\n\n"}
  ]
  ```
* **Analisis & Insight:**
  Model GPT-2 versi ringkas (`distilgpt2`) mampu melanjutkan teks secara koheren berdasarkan prompt yang diberikan. Meskipun kalimat kedua sedikit repetitif (*"learn from one another without ever having to learn from another"*), kalimat pertama secara logis menjelaskan esensi utama dari NLP.

#### **B. Masked Language Modeling (TODO 3.5)**
* **Kode Implementasi:**
  ```python
  unmasker = pipeline("fill-mask", "distilroberta-base")
  unmasker("Python is a popular programming language for <mask> development.", top_k=4)
  ```
* **Hasil Keluaran (Output):**
  ```json
  [
    {"score": 0.5208284258842468, "token": 3748, "token_str": " web", "sequence": "Python is a popular programming language for web development."},
    {"score": 0.09527309238910675, "token": 2257, "token_str": " software", "sequence": "Python is a popular programming language for software development."},
    {"score": 0.0876326858997345, "token": 2502, "token_str": " application", "sequence": "Python is a popular programming language for application development."},
    {"score": 0.0228279996663332, "token": 6494, "token_str": " Web", "sequence": "Python is a popular programming language for Web development."}
  ]
  ```
* **Analisis & Insight:**
  Model MLM (`distilroberta-base`) memprediksi kata bertanda `<mask\>` dengan sangat logis. Kata `"web"` menempati probabilitas tertinggi (52.08%), diikuti oleh `"software"` dan `"application"`. Ini membuktikan bahwa representasi semantik RoBERTa sangat kuat dalam memahami keterkaitan sintaksis dan konteks industri teknologi.

---

### **4. Contoh 4 - Named Entity Recognition (TODO 4)**
* **Kode Implementasi:**
  ```python
  ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
  ner("I live in New York and I love working at Google.")
  ```
* **Hasil Keluaran (Output):**
  ```json
  [
    {"entity_group": "LOC", "score": 0.99932605, "word": "New York", "start": 10, "end": 18},
    {"entity_group": "ORG", "score": 0.9987942, "word": "Google", "start": 41, "end": 47}
  ]
  ```
* **Analisis & Insight:**
  Model NER berbasis BERT-large mengenali entitas nama geografi (`"New York"` sebagai `LOC`) dan nama organisasi (`"Google"` sebagai `ORG`) dengan tingkat kepastian di atas 99.8%. Parameter `aggregation_strategy="simple"` memastikan kata majemuk seperti "New York" digabungkan secara utuh alih-alih dipecah menjadi token individual.

---

### **5. Contoh 5 - Question Answering (TODO 5)**
* **Kode Implementasi:**
  ```python
  qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
  question = "Where is Google's headquarters located?"
  context = "Google's headquarters, Googleplex, is located in Mountain View, California, United States."
  qa_model(question = question, context = context)
  ```
* **Hasil Keluaran (Output):**
  ```json
  {
    "score": 0.4008876383304596,
    "start": 49,
    "end": 89,
    "answer": "Mountain View, California, United States"
  }
  ```
* **Analisis & Insight:**
  Model mengekstrak jawaban yang benar dari teks konteks yaitu `"Mountain View, California, United States"`. Skor keyakinan sebesar 40.08% dipengaruhi oleh panjangnya teks entitas lokasi yang diekstrak, namun jawaban tersebut secara semantik tetap tepat sasaran.

---

### **6. Contoh 6 - Text Summarization (TODO 6)**
* **Kode Implementasi:**
  ```python
  summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
  summarizer(
      """
  Natural language processing (NLP) is a subfield of computer science, information engineering, and artificial intelligence concerned with the interactions between computers and human languages, in particular how to program computers to process and analyze large amounts of natural language data. The goal is a computer capable of "understanding" the contents of documents, including the contextual nuances of the language within them. The technology can then accurately extract information and insights contained in the documents as well as categorize and organize the documents themselves. Challenges in natural language processing frequently involve speech recognition, natural-language understanding, and natural-language generation.
  """
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  [{"summary_text": " Natural language processing (NLP) is a subfield of computer science, information engineering, and artificial intelligence concerned with the interactions between computers and human languages . The goal is a computer capable of \"understanding\" the contents of documents, including the contextual nuances of the language within them . The technology can then extract information and insights contained in the documents ."}]
  ```
* **Analisis & Insight:**
  Model summarization berhasil merangkum paragraf penjelasan NLP yang cukup panjang menjadi beberapa kalimat inti tanpa kehilangan informasi penting. Model menyaring bagian-bagian penjelas tambahan dan fokus pada definisi mendasar serta kapabilitas utama dari teknologi NLP.

---

### **7. Contoh 7 - Translation (TODO 7)**
* **Kode Implementasi:**
  ```python
  translator_id = pipeline("translation", model="Helsinki-NLP/opus-mt-id-fr")
  translator_id("Saya sangat suka belajar kecerdasan buatan.")
  ```
* **Hasil Keluaran (Output):**
  ```json
  [{"translation_text": "J'aime beaucoup étudier l'intelligence artificielle."}]
  ```
* **Analisis & Insight:**
  Hasil terjemahan dari Bahasa Indonesia ke Bahasa Prancis sangat natural dan tata bahasanya tepat. Frasa *"Saya sangat suka"* diterjemahkan dengan baik menjadi *"J'aime beaucoup"*, dan *"kecerdasan buatan"* diterjemahkan tepat sebagai *"l'intelligence artificielle"*.

---

## **Part 2: Exercises (Let's Practice)**

Bagian ini mendokumentasikan hasil pengerjaan 7 Latihan Praktik (*Exercises*) yang ada pada bagian akhir notebook.

### **Exercise 1 - Sentiment Analysis (Twitter Roberta vs Default)**
* **Kode Implementasi (Twitter Roberta):**
  ```python
  specific_model = pipeline(model="cardiffnlp/twitter-roberta-base-sentiment")
  data = "Artificial intelligence and automation are already causing friction in the workforce. Should schools revamp existing programs for topics like #AI, or are new research areas required?"
  specific_model(data)
  ```
* **Hasil Keluaran (Specific Model):**
  ```json
  [{"label": "LABEL_1", "score": 0.5272253155708313}]
  ```
* **Kode Implementasi (Default Model):**
  ```python
  original_model = pipeline("sentiment-analysis")
  data = "Artificial intelligence and automation are already causing friction in the workforce. Should schools revamp existing programs for topics like #AI, or are new research areas required?"
  original_model(data)
  ```
* **Hasil Keluaran (Default Model):**
  ```json
  [{"label": "NEGATIVE", "score": 0.9989722967147827}]
  ```
* **Analisis & Perbandingan:**
  * Model Twitter RoBERTa mengklasifikasikan kalimat tersebut sebagai **LABEL_1 (Netral)** dengan skor 52.72%.
  * Model Default (`distilbert-base-uncased`) mengklasifikasikannya sebagai **NEGATIVE** dengan keyakinan ekstrem sebesar 99.90%.
  * **Insight:** Kalimat di atas sebenarnya merupakan sebuah pertanyaan akademis/kebijakan mengenai masa depan kurikulum sekolah di era AI. Nada bicaranya netral dan diskursif. Namun, model default langsung melabelinya negatif karena terpicu kata-kata sensitif seperti *"friction"* (gesekan) dan *"causes friction"*. Model khusus Twitter lebih mengenali gaya bahasa opini/diskusi di media sosial dan memberikan klasifikasi netral yang jauh lebih akurat.

---

### **Exercise 2 - Topic Classification**
* **Kode Implementasi:**
  ```python
  classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
  classifier(
      "I love travelling and learning new cultures",
      candidate_labels=["art", "education", "travel"],
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  {
    "sequence": "I love travelling and learning new cultures",
    "labels": ["travel", "education", "art"],
    "scores": [0.9902300238609314, 0.005778131075203419, 0.003991869743913412]
  }
  ```
* **Analisis & Insight:**
  Model secara instan melabeli teks tersebut sebagai `"travel"` dengan keyakinan mutlak (99.02%). Hal ini menunjukkan kemampuan inferensi relasi semantik yang sangat tinggi dari model BART-large pada konsep *Zero-Shot*.

---

### **Exercise 3 - Text Generation Models**
* **Kode Implementasi:**
  ```python
  generator = pipeline('text-generation', model = 'gpt2')
  generator("Hello, I'm a language model", max_length = 30, num_return_sequences=3)
  ```
* **Hasil Keluaran (Output):**
  ```json
  [
    {"generated_text": "Hello, I'm a language modeler. I write this so you can see how I'm applying language modeling to your business..."},
    {"generated_text": "Hello, I'm a language modeler. I just have no idea how to do it. My wife and I live in San Francisco..."},
    {"generated_text": "Hello, I'm a language model, not a class. As you may have noticed in the preceding post..."}
  ]
  ```
* **Analisis & Insight:**
  Dengan menggunakan parameter `num_return_sequences=3`, GPT-2 menghasilkan 3 alternatif teks lanjutan yang bervariasi secara sintaksis dan semantik. Hal ini dikarenakan proses dekoding model menggunakan pengambilan sampel probabilitas (*probability sampling*), yang menghasilkan variasi teks yang kaya namun terkadang melenceng dari konteks logika awal.

---

### **Exercise 4 - Named Entity Recognition**
* **Kode Implementasi:**
  ```python
  nlp = pipeline("ner", model="Jean-Baptiste/camembert-ner", aggregation_strategy="simple")
  example = "Her name is Anjela and she lives in Seoul."
  ner_results = nlp(example)
  print(ner_results)
  ```
* **Hasil Keluaran (Output):**
  ```json
  [
    {"entity_group": "PER", "score": 0.9481442, "word": "Anjela", "start": 11, "end": 18},
    {"entity_group": "LOC", "score": 0.9986114, "word": "Seoul", "start": 35, "end": 41}
  ]
  ```
* **Analisis & Insight:**
  Model `camembert-ner` mendeteksi entitas `"Anjela"` sebagai Person (`PER`) dan `"Seoul"` sebagai Location (`LOC`) dengan sukses. Ini menunjukkan model token klasifikasi memiliki batas toleransi yang sangat baik terhadap nama-nama internasional di luar dataset aslinya.

---

### **Exercise 5 - Question Answering**
* **Kode Implementasi:**
  ```python
  question_answerer = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
  question_answerer(
      question="Which lake is one of the five Great Lakes of North America?",
      context="Lake Ontario is one of the five Great Lakes of North America. It is surrounded on the north, west, and southwest by the Canadian province of Ontario, and on the south and east by the U.S. state of New York, whose water boundaries, along the international border, meet in the middle of the lake.",
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  {
    "score": 0.9834363460540771,
    "start": 0,
    "end": 12,
    "answer": "Lake Ontario"
  }
  ```
* **Analisis & Insight:**
  Jawaban `"Lake Ontario"` diekstrak dengan tingkat akurasi tinggi (98.34%). Model ekstraktif ini bekerja sangat baik ketika pertanyaan memiliki struktur kalimat dan kata kunci yang persis sama dengan yang tertulis di dalam paragraf konteks.

---

### **Exercise 6 - Text Summarization**
* **Kode Implementasi:**
  ```python
  summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", max_length=59)
  summarizer(
      """
  Lake Superior in central North America is the largest freshwater lake in the world by surface area and the third-largest by volume, holding 10% of the world's surface fresh water. The northern and westernmost of the Great Lakes of North America, it straddles the Canada–United States border with the province of Ontario to the north, and the states of Minnesota to the northwest and Wisconsin and Michigan to the south. It drains into Lake Huron via St. Marys River and through the lower Great Lakes to the St. Lawrence River and the Atlantic Ocean.
  """
  )
  ```
* **Hasil Keluaran (Output):**
  ```json
  [{
    "summary_text": " Lake Superior is the largest freshwater lake in the world by surface area . It holds 10% of the world's surface fresh water . It straddles the Canada–U.S. border with the province of Ontario to the north . It drains into Lake Huron via St. Marys River and through the lower Great Lakes to the St. Lawrence River and the Atlantic Ocean ."
  }]
  ```
* **Analisis & Insight:**
  Model secara efektif memadatkan kalimat berbelit-belit menjadi poin-poin data geografi yang padat. Walau panjang ringkasan dibatasi oleh `max_length=59`, model berhasil mempertahankan relasi fakta geografi (luas, persentase air tawar dunia, perbatasan negara, dan saluran air pembuangan).

---

### **Exercise 7 - Translation**
* **Kode Implementasi:**
  ```python
  translator = pipeline("translation_en_to_de", model="t5-small")
  print(translator("New York is my favourite city", max_length=40))
  ```
* **Hasil Keluaran (Output):**
  ```json
  [{"translation_text": "New York ist meine Lieblingsstadt"}]
  ```
* **Analisis & Insight:**
  Menggunakan model `t5-small` dengan prefix tugas terjemahan Inggris-ke-Jerman, model menghasilkan output bahasa Jerman yang sempurna: *"New York ist meine Lieblingsstadt"*. T5 mampu menangani struktur sintaksis Jerman seperti keselarasan gender kata benda feminim (*"meine Lieblingsstadt"*).

---

## **Part 3: Project Reflection & Insights**

### **1. Apa yang dipelajari dari proyek ini?**
Melalui proyek ini, kita memahami bagaimana memanfaatkan library `transformers` dari Hugging Face untuk menyelesaikan berbagai tugas NLP hanya dengan beberapa baris kode menggunakan API `pipeline()`. Proyek ini mengajarkan pentingnya pemahaman versi library (terutama penanganan perbedaan arsitektur pipeline pada Transformers v4 vs v5, di mana inisialisasi berbasis model lebih direkomendasikan dibandingkan alias tugas string).

### **2. Mengapa model khusus (Fine-Tuned) lebih baik dibanding model umum?**
Berdasarkan perbandingan pada **Exercise 1**, model umum (`distilbert-base-uncased-finetuned-sst-2-english`) mengalami salah klasifikasi sentimen negatif (99.90%) pada kalimat diskusi netral yang menggunakan kata bernada gesekan seperti *"friction"*. Sebaliknya, model spesifik tweet (`cardiffnlp/twitter-roberta-base-sentiment`) berhasil mendeteksi nada netral (LABEL_1). Ini membuktikan bahwa model yang telah dilatih pada distribusi data spesifik (media sosial, bahasa medis, hukum) memahami nuansa slang, format, dan ekspresi khusus jauh lebih baik daripada model generalis.

### **3. Apa batasan dari model Zero-Shot atau Pre-Trained?**
* **Bias Domain:** Model zero-shot atau pre-trained dilatih menggunakan korpus data umum internet. Ketika dihadapkan pada teks industri yang sangat khusus (misal: analisis resep obat medis, istilah hukum Indonesia kuno), akurasinya menurun drastis.
* **Kebutuhan Komputasi:** Model pre-trained besar seperti BART membutuhkan kapasitas VRAM/RAM yang besar untuk melakukan klasifikasi dinamis secara real-time.
* **Hallucination:** Pada tugas generatif, model pre-trained rentan memunculkan fakta palsu (*hallucination*) yang tidak didasarkan pada kebenaran faktual.

### **4. Bagaimana Transformer mengungguli RNN/LSTM dalam NLP?**
Arsitektur RNN dan LSTM memproses data teks secara sekuensial (kata demi kata). Hal ini menyebabkan keterbatasan performa:
* **Bottleneck Sekuensial:** RNN tidak dapat diparalelkan secara efisien pada GPU modern, membuat pelatihan pada dataset raksasa menjadi lambat.
* **Vanishing/Exploding Gradient:** RNN kesulitan mengingat hubungan konteks kata yang jaraknya sangat jauh di awal kalimat.

**Transformer** mengatasi masalah ini melalui mekanisme **Self-Attention** yang memproses seluruh kata dalam kalimat secara paralel sekaligus. Attention memungkinkan model memberikan bobot keterkaitan antara setiap kata dalam kalimat secara langsung tanpa melihat jaraknya, sehingga menghasilkan pemahaman kontekstual yang jauh lebih kaya, cepat dilatih, dan skalabel untuk dataset skala web.