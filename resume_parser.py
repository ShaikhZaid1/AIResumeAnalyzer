# resume_parser.py - Resume Text Extraction and Parsing
"""
This module handles:
1. Text extraction from PDF and DOCX files
2. Parsing resume into structured sections
3. Named Entity Recognition (NER) for contact info

NLP Concepts Covered:
- Document processing
- Regular expressions (regex)
- Named Entity Recognition
- Text segmentation
"""

import re
import spacy
from typing import Dict, List
import PyPDF2
import docx

class ResumeParser:
    """
    Extracts and parses information from resumes.
    
    ML/NLP Concepts:
    - Uses spaCy: Industrial-strength NLP library
    - NER: Named Entity Recognition to find names, orgs, etc.
    - Regex: Pattern matching for structured data (email, phone)
    """
    
    def __init__(self):
        """
        Initialize the parser with spaCy model.
        
        Why spaCy?
        - Pre-trained on large corpus (learns from millions of texts)
        - Provides NER, POS tagging, dependency parsing
        - Much faster than training your own model
        
        We use 'en_core_web_sm': Small English model
        Trade-off: Faster but less accurate than 'lg' (large) model
        """
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'])
            self.nlp = spacy.load('en_core_web_sm')
    
    def extract_text(self, uploaded_file) -> str:
        """
        Extract text from PDF or DOCX file.
        
        Preprocessing Step:
        Raw documents → Plain text
        This is essential before any NLP can happen.
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            str: Extracted text from the document
        """
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension == 'pdf':
            return self._extract_from_pdf(uploaded_file)
        elif file_extension in ['docx', 'doc']:
            return self._extract_from_docx(uploaded_file)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
    
    def _extract_from_pdf(self, pdf_file) -> str:
        """
        Extract text from PDF using PyPDF2.
        
        How it works:
        1. Create a PDF reader object
        2. Iterate through each page
        3. Extract text from each page
        4. Concatenate all text
        
        Limitation: Only works with text-based PDFs
        (Scanned images need OCR - Optical Character Recognition)
        """
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            
            for page in pdf_reader.pages:
                text += page.extract_text()
            
            return text.strip()
        except Exception as e:
            print(f"Error extracting PDF: {e}")
            return ""
    
    def _extract_from_docx(self, docx_file) -> str:
        """
        Extract text from DOCX using python-docx.
        
        How it works:
        1. Open document
        2. Iterate through paragraphs
        3. Extract text from each paragraph
        4. Join with newlines
        
        Advantage: DOCX files are well-structured XML
        Easy to extract formatting, tables, etc.
        """
        try:
            doc = docx.Document(docx_file)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text.strip()
        except Exception as e:
            print(f"Error extracting DOCX: {e}")
            return ""
    
    def parse_resume(self, text: str) -> Dict:
        """
        Parse resume text into structured sections.
        
        NLP Concept: Information Extraction
        Goal: Transform unstructured text → structured data
        
        Techniques used:
        1. Regular Expressions: For emails, phones (pattern matching)
        2. spaCy NER: For names, organizations
        3. Keyword spotting: For section identification
        
        Args:
            text: Raw resume text
            
        Returns:
            Dict with extracted information
        """
        # Process text with spaCy
        # This creates a Doc object with linguistic annotations
        doc = self.nlp(text)
        
        parsed_data = {
            'email': self._extract_email(text),
            'phone': self._extract_phone(text),
            'name': self._extract_name(doc),
            'skills': self._extract_skills_section(text),
            'education': self._extract_education(text),
            'experience': self._extract_experience(text)
        }
        
        return parsed_data
    
    def _extract_email(self, text: str) -> str:
        """
        Extract email using regex pattern matching.
        
        ML Concept: Pattern Recognition (Rule-based)
        
        Regex pattern breakdown:
        \\b         - Word boundary
        [A-Za-z0-9._%+-]+  - Username part (letters, numbers, special chars)
        @           - Literal @ symbol
        [A-Za-z0-9.-]+     - Domain name
        \\.         - Literal dot
        [A-Z|a-z]{2,}      - Top-level domain (com, org, etc.)
        \\b         - Word boundary
        
        This is a deterministic rule, not learned from data.
        """
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        match = re.search(email_pattern, text)
        return match.group(0) if match else "Not found"
    
    def _extract_phone(self, text: str) -> str:
        """
        Extract phone number using regex.
        
        Pattern matches various formats:
        - (123) 456-7890
        - 123-456-7890
        - 123.456.7890
        - 1234567890
        
        Limitation: Only works for US/standard formats
        International numbers need different patterns
        """
        phone_pattern = r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        match = re.search(phone_pattern, text)
        return match.group(0) if match else "Not found"
    
    def _extract_name(self, doc) -> str:
        """
        Extract person's name using spaCy NER.
        
        NLP Concept: Named Entity Recognition (NER)
        
        How spaCy NER works:
        1. Trained on labeled data (millions of texts with entities marked)
        2. Uses neural network (BiLSTM-CNN architecture)
        3. Predicts entity types: PERSON, ORG, GPE (location), etc.
        
        Why it works:
        - Learns patterns: "Mr. John Smith" → PERSON
        - Context matters: "Apple" could be ORG or fruit
        - Statistical approach vs. rule-based
        
        Entity types:
        - PERSON: People's names
        - ORG: Organizations
        - GPE: Geo-political entities (countries, cities)
        - DATE: Dates
        - And many more...
        """
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                return ent.text
        
        # Fallback: Use first proper noun
        for token in doc:
            if token.pos_ == 'PROPN':  # Proper noun
                return token.text
        
        return "Not found"
    
    def _extract_skills_section(self, text: str) -> List[str]:
        """
        Extract skills section from resume.
        
        Approach: Find "Skills" section using keywords
        Then extract text until next section
        
        Common section headers:
        - Skills
        - Technical Skills
        - Core Competencies
        - Expertise
        
        This is a simple heuristic approach.
        More advanced: Use ML to classify sections
        """
        # Look for skills section
        skills_pattern = r'(?:SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES|EXPERTISE)[\s:]*\n(.*?)(?:\n[A-Z]{2,}|\Z)'
        
        match = re.search(skills_pattern, text.upper(), re.DOTALL)
        
        if match:
            skills_text = match.group(1)
            # Split by common delimiters
            skills = re.split(r'[,;\n•·]', skills_text)
            return [s.strip() for s in skills if s.strip()]
        
        return []
    
    def _extract_education(self, text: str) -> List[str]:
        """
        Extract education information.
        
        Technique: Keyword matching + pattern recognition
        
        Look for:
        - Degree names (Bachelor, Master, PhD, B.Tech, etc.)
        - Universities (pattern: words followed by "University")
        - Years (pattern: 4 digits from 1950-2030)
        
        Combines multiple patterns for robust extraction.
        """
        education = []
        
        # Patterns for degrees
        degree_patterns = [
            r'Bachelor[\'s]*\s+(?:of\s+)?[\w\s]+',
            r'Master[\'s]*\s+(?:of\s+)?[\w\s]+',
            r'PhD|Ph\.D\.',
            r'B\.Tech|M\.Tech|B\.E\.|M\.E\.',
            r'B\.Sc\.|M\.Sc\.'
        ]
        
        for pattern in degree_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            education.extend(matches)
        
        # Find university names
        university_pattern = r'[\w\s]+University|[\w\s]+College|[\w\s]+Institute'
        universities = re.findall(university_pattern, text, re.IGNORECASE)
        education.extend(universities[:3])  # Limit to 3
        
        return list(set(education))  # Remove duplicates
    
    def _extract_experience(self, text: str) -> List[str]:
        """
        Extract work experience.
        
        Look for common job titles and company indicators.
        
        Job title patterns:
        - Engineer, Developer, Analyst, Manager, etc.
        - Usually followed by "at" + company name
        
        Company indicators:
        - "Inc.", "LLC", "Ltd.", "Corp."
        - Capitalized multi-word phrases
        
        Limitation: May miss non-standard titles
        Better approach: Train a sequence labeling model
        """
        experience = []
        
        # Common job title keywords
        job_keywords = [
            'Engineer', 'Developer', 'Analyst', 'Scientist',
            'Manager', 'Lead', 'Senior', 'Junior',
            'Consultant', 'Specialist', 'Architect'
        ]
        
        lines = text.split('\n')
        
        for line in lines:
            # Check if line contains job keywords
            for keyword in job_keywords:
                if keyword.lower() in line.lower():
                    experience.append(line.strip())
                    break
        
        return list(set(experience))[:5]  # Limit to 5, remove duplicates
    
    def get_text_statistics(self, text: str) -> Dict:
        """
        Get basic statistics about the resume text.
        
        Useful for:
        - Quality checks
        - Feature engineering for ML models
        - Understanding document structure
        
        Returns metrics like word count, sentence count, etc.
        """
        doc = self.nlp(text)
        
        return {
            'word_count': len([token for token in doc if not token.is_punct]),
            'sentence_count': len(list(doc.sents)),
            'char_count': len(text),
            'avg_word_length': sum(len(token.text) for token in doc if not token.is_punct) / max(len([token for token in doc if not token.is_punct]), 1)
        }


# ============================================================================
# EXAMPLE USAGE (for testing)
# ============================================================================

if __name__ == "__main__":
    # Test the parser with sample text
    sample_resume = """
    John Doe
    Email: john.doe@email.com
    Phone: (555) 123-4567
    
    SKILLS
    Python, Machine Learning, SQL, TensorFlow, scikit-learn, Data Analysis
    
    EDUCATION
    Bachelor of Science in Computer Science
    Stanford University (2018-2022)
    
    EXPERIENCE
    Machine Learning Engineer at Tech Corp (2022-Present)
    - Developed ML models for recommendation systems
    - Worked with Python, TensorFlow, and AWS
    
    Data Analyst Intern at Data Inc (2021)
    - Analyzed customer data using SQL and Python
    - Created visualizations and reports
    """
    
    parser = ResumeParser()
    
    # Test email extraction
    print("Email:", parser._extract_email(sample_resume))
    
    # Test phone extraction
    print("Phone:", parser._extract_phone(sample_resume))
    
    # Test full parsing
    parsed = parser.parse_resume(sample_resume)
    print("\nParsed Resume:")
    for key, value in parsed.items():
        print(f"{key}: {value}")
