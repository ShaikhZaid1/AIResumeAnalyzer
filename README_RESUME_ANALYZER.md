# 🎓 AI Resume Analyzer & Job Recommendation System

A complete Machine Learning and NLP project for learning how real ML systems are built.

## 📚 What You'll Learn

This project teaches you:

### 1. **Natural Language Processing (NLP)**
- Text extraction from documents
- Named Entity Recognition (NER)
- Information extraction
- Pattern matching with regex
- Text preprocessing and normalization

### 2. **Machine Learning Concepts**
- Feature extraction (skills as features)
- Similarity measures (Jaccard, Cosine)
- Recommendation systems
- Content-based filtering
- Ranking algorithms

### 3. **Software Engineering**
- Project structure and organization
- Modular code design
- API design patterns
- Web application development

---

## 🎯 Project Features

✅ **Resume Upload** - PDF and DOCX support
✅ **Text Extraction** - Extract text from documents  
✅ **Resume Parsing** - Extract skills, education, experience
✅ **Skill Detection** - NLP-based skill extraction
✅ **Job Matching** - Recommend suitable roles
✅ **Skill Gap Analysis** - Identify missing skills

---

## 🏗️ Project Structure

```
resume-analyzer/
│
├── app.py                  # Main Streamlit application (Frontend)
├── resume_parser.py        # Resume text extraction & parsing (NLP)
├── skill_extractor.py      # Skill detection using NLP
├── job_recommender.py      # Job recommendation system (ML)
├── skills_database.csv     # Skills database (auto-generated)
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

### File Explanations:

**app.py** (Main Application)
- Streamlit web interface
- User interaction handling
- Component integration
- Result visualization

**resume_parser.py** (NLP Module)
- PDF/DOCX text extraction
- Named Entity Recognition
- Contact info extraction
- Section segmentation

**skill_extractor.py** (Feature Extraction)
- Skill detection using keywords
- spaCy NER for tech terms
- Skill categorization
- Feature engineering

**job_recommender.py** (ML Module)
- Similarity calculation
- Job matching algorithm
- Ranking system
- Learning path generation

---

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` - Web framework
- `spacy` - NLP library
- `pandas` - Data manipulation
- `PyPDF2` - PDF processing
- `python-docx` - Word document processing

### Step 2: Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

This downloads a pre-trained English NLP model (~12MB).

**What is this model?**
- Trained on millions of English texts
- Includes Named Entity Recognition
- Provides POS tagging, dependency parsing
- Essential for NLP tasks

### Step 3: Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📖 How to Use

1. **Upload Resume**
   - Click "Browse files"
   - Select PDF or DOCX resume
   - Wait for processing

2. **View Analysis**
   - See extracted skills
   - Check parsed sections
   - Review contact info

3. **Get Recommendations**
   - See matched job roles
   - Check match percentages
   - Identify skill gaps

4. **Plan Learning**
   - Select target role
   - View required skills
   - Get learning path

---

## 🧠 ML/NLP Concepts Explained

### 1. Named Entity Recognition (NER)

**What it is:**
- Identifies entities in text (names, organizations, locations)
- Uses neural networks trained on labeled data
- Predicts entity types for each word

**In this project:**
```python
doc = nlp(text)
for ent in doc.ents:
    if ent.label_ == 'PERSON':
        print(ent.text)  # Extracts name
```

**How it works:**
1. Text → Tokenization → Word vectors
2. BiLSTM processes sequence
3. CRF layer predicts entity tags
4. Output: Labeled entities

### 2. Feature Extraction

**What it is:**
- Converting text to numerical features
- Skills are our "features" for ML

**In this project:**
- Extract skills from resume
- Skills = Features for job matching
- More skills = More features = Better matching

**Why important:**
- ML models need numbers, not text
- Good features = Better predictions
- Feature quality > Model complexity

### 3. Similarity Measures

**Jaccard Similarity:**
```
J(A,B) = |A ∩ B| / |A ∪ B|

Example:
Skills = {Python, SQL, ML}
Job = {Python, SQL, Java}
Common = {Python, SQL} = 2
Total = {Python, SQL, ML, Java} = 4
Jaccard = 2/4 = 0.5
```

**Cosine Similarity:**
```
cos(θ) = (A · B) / (||A|| × ||B||)

Better for high-dimensional data
Used in NLP, recommender systems
```

### 4. Recommendation Systems

**Types:**
1. **Content-Based** (we use this)
   - Match user profile with item features
   - User skills ↔ Job requirements

2. **Collaborative Filtering**
   - "Users like you also liked..."
   - Requires user-item interaction data

3. **Hybrid**
   - Combines both approaches
   - Best of both worlds

**Our Algorithm:**
```python
1. For each job:
   - Calculate skill overlap
   - Weight required vs preferred
   - Compute match score
2. Rank by score
3. Return top N jobs
```

### 5. Information Extraction

**Pipeline:**
```
Raw Text → Tokenization → POS Tagging → NER → Structured Data

Example:
"John works at Google" →
{
  'name': 'John',
  'organization': 'Google',
  'relationship': 'works_at'
}
```

---

## 📊 Code Examples

### Extract Skills

```python
from skill_extractor import SkillExtractor

extractor = SkillExtractor()
text = "I have 3 years of Python and Machine Learning experience"

skills = extractor.extract_skills(text)
# Output: ['Python', 'Machine Learning']
```

### Parse Resume

```python
from resume_parser import ResumeParser

parser = ResumeParser()
with open('resume.pdf', 'rb') as file:
    text = parser.extract_text(file)
    parsed_data = parser.parse_resume(text)

print(parsed_data['email'])
print(parsed_data['skills'])
```

### Get Job Recommendations

```python
from job_recommender import JobRecommender

recommender = JobRecommender()
user_skills = ['Python', 'SQL', 'Machine Learning']

jobs = recommender.recommend_jobs(user_skills, top_n=3)

for job in jobs:
    print(f"{job['title']}: {job['match_percentage']}%")
```

---

## 🎯 Sample Resume for Testing

Create a file `sample_resume.txt`:

```
JOHN DOE
Email: john.doe@email.com
Phone: (555) 123-4567

SUMMARY
Data Scientist with 3 years of experience in machine learning and data analysis.

SKILLS
Python, Machine Learning, SQL, TensorFlow, pandas, NumPy, scikit-learn, 
Data Analysis, Statistics, Git, AWS, Docker

EDUCATION
Master of Science in Computer Science
Stanford University (2020-2022)

Bachelor of Science in Mathematics
UC Berkeley (2016-2020)

EXPERIENCE
Data Scientist at Tech Corp (2022-Present)
- Built machine learning models for customer churn prediction
- Developed NLP systems for sentiment analysis
- Worked with Python, TensorFlow, and AWS

Data Analyst Intern at Analytics Inc (2021)
- Analyzed sales data using SQL and Python
- Created dashboards in Tableau
- Presented insights to stakeholders

PROJECTS
Recommendation System using Collaborative Filtering
Image Classification using Deep Learning
Stock Price Prediction using LSTM
```

---

## 🔧 Customization

### Add New Skills

Edit `skills_database.csv` or modify `_create_default_skills()` in `skill_extractor.py`:

```python
'skill': [
    'Python', 'Java', 'Your New Skill'
],
'category': [
    'Programming', 'Programming', 'Your Category'
]
```

### Add New Jobs

Edit `_create_jobs_database()` in `job_recommender.py`:

```python
{
    'title': 'Your New Job',
    'required_skills': ['Skill1', 'Skill2'],
    'preferred_skills': ['Skill3'],
    'description': 'Job description here',
    'salary_range': '$X - $Y',
    'experience_level': 'Entry/Mid/Senior'
}
```

### Improve Skill Extraction

1. **Add more patterns:**
```python
# In skill_extractor.py
variations = {
    'Machine Learning': ['ml', 'machine learning', 'machine-learning', 'ML']
}
```

2. **Use fuzzy matching:**
```python
from fuzzywuzzy import fuzz
if fuzz.ratio(word, skill) > 80:
    detected_skills.add(skill)
```

---

## 📈 Next Steps / Improvements

### Easy:
- [ ] Add more job roles
- [ ] Expand skill database
- [ ] Improve UI design
- [ ] Add export to PDF

### Medium:
- [ ] Use word embeddings (Word2Vec)
- [ ] Implement fuzzy matching
- [ ] Add skill clustering
- [ ] Web scraping for real jobs

### Advanced:
- [ ] Train custom NER model
- [ ] Use BERT embeddings
- [ ] Add collaborative filtering
- [ ] Build Chrome extension
- [ ] Deploy to cloud

---

## 🐛 Troubleshooting

**Issue:** spaCy model not found
```bash
python -m spacy download en_core_web_sm
```

**Issue:** PDF extraction fails
- Make sure PDF is text-based (not scanned image)
- Try converting to DOCX

**Issue:** No skills detected
- Check if skills are in database
- Add more skill variations
- Ensure clear "SKILLS" section in resume

---

## 📚 Learning Resources

### NLP:
- [spaCy Course](https://course.spacy.io)
- [NLP with Python (NLTK Book)](https://www.nltk.org/book/)
- [Hugging Face NLP Course](https://huggingface.co/course)

### Machine Learning:
- [Andrew Ng's ML Course](https://www.coursera.org/learn/machine-learning)
- [Fast.ai](https://www.fast.ai/)
- [scikit-learn Documentation](https://scikit-learn.org/)

### Recommendation Systems:
- [Recommender Systems Specialization](https://www.coursera.org/specializations/recommender-systems)
- [Building Recommender Systems with Python](https://realpython.com/build-recommendation-engine-collaborative-filtering/)

---

## 🎓 Key Takeaways

After completing this project, you now understand:

1. **How to extract information from unstructured text**
   - PDF/DOCX processing
   - Regular expressions
   - NLP pipelines

2. **How recommendation systems work**
   - Similarity measures
   - Ranking algorithms
   - Feature matching

3. **How to build ML applications**
   - Project structure
   - Component integration
   - User interface design

4. **Real-world NLP techniques**
   - Named Entity Recognition
   - Information extraction
   - Text classification

---

## 🚀 What's Next?

### Build Similar Projects:
- **Job Search Engine** - Scrape and recommend jobs
- **Resume Builder** - AI-powered resume creation
- **Interview Prep** - Question recommendation system
- **Skill Assessment** - Test user skills with quizzes

### Enhance This Project:
- Add real job data (LinkedIn API, web scraping)
- Use deep learning for better extraction
- Build mobile app version
- Add user accounts and history

---

## 💡 Tips for Learning

1. **Read the code comments** - They explain ML/NLP concepts
2. **Experiment** - Change parameters, add features
3. **Debug** - Use print statements to understand flow
4. **Extend** - Try implementing suggested improvements
5. **Share** - Deploy and get real user feedback

---

## 📜 License

This is an educational project. Feel free to use and modify for learning purposes.

---

## 🙏 Acknowledgments

Built for students learning Machine Learning and NLP.

**Technologies Used:**
- Python
- spaCy (NLP)
- Streamlit (Web framework)
- pandas (Data processing)
- PyPDF2 (PDF processing)

---

**Made with ❤️ for learning ML & NLP**

*This project demonstrates real-world applications of Machine Learning and Natural Language Processing in an easy-to-understand way.*
