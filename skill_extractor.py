# skill_extractor.py - Skill Detection and Extraction
"""
This module implements skill extraction using NLP techniques.

ML/NLP Concepts:
- Feature extraction (skills as features)
- Keyword matching
- Entity recognition
- Similarity measures
- Text normalization

This is a hybrid approach:
- Rule-based: Keyword dictionary matching
- Statistical: spaCy NER for context
"""

import spacy
import pandas as pd
from typing import List, Set, Dict
import re
import os

class SkillExtractor:
    """
    Extracts technical and soft skills from resume text.
    
    Approach:
    1. Load predefined skill database (supervised learning data)
    2. Match skills using multiple techniques
    3. Normalize and deduplicate results
    
    Why this matters in ML:
    - Skills are FEATURES for job matching
    - Feature quality directly impacts model performance
    - Good features → Better recommendations
    """
    
    def __init__(self, skills_db_path='skills_database.csv'):
        """
        Initialize skill extractor with pre-defined skills.
        
        Concept: Knowledge Base
        - We use a curated list of skills (domain knowledge)
        - This is supervised learning: we tell the model what to look for
        - Alternative: Unsupervised - learn skills from data automatically
        
        Trade-off:
        - Supervised: More accurate but needs manual curation
        - Unsupervised: Scalable but may find irrelevant patterns
        """
        # Load spaCy for NLP
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except:
            import subprocess
            subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'])
            self.nlp = spacy.load('en_core_web_sm')
        
        # Load skill database
        self.skills_db = self._load_skills_database(skills_db_path)
        
        # Create skill lookup sets for fast matching
        # Set operations (O(1) lookup) vs List (O(n) lookup)
        self.all_skills = set(self.skills_db['skill'].str.lower())
        
        # Group skills by category
        self.skill_categories = self._create_skill_categories()
    
    def _load_skills_database(self, path: str) -> pd.DataFrame:
        """
        Load skills from CSV database.
        
        If file doesn't exist, create a default database.
        
        Database structure:
        - skill: Skill name
        - category: Technical, Soft, Domain, etc.
        - level: Beginner, Intermediate, Advanced
        - related_jobs: Which jobs need this skill
        
        This is our "training data" for skill recognition.
        """
        if os.path.exists(path):
            return pd.read_csv(path)
        else:
            # Create default skills database
            default_skills = self._create_default_skills()
            df = pd.DataFrame(default_skills)
            df.to_csv(path, index=False)
            return df
    
    def _create_default_skills(self) -> Dict:
        """
        Create a comprehensive default skills database.
        
        Categories:
        1. Programming Languages
        2. Frameworks/Libraries
        3. Databases
        4. Cloud/DevOps
        5. Data Science/ML
        6. Soft Skills
        
        In production, this would be much larger and
        regularly updated from job postings.
        """
        return {
            'skill': [
                # Programming Languages
                'Python', 'Java', 'JavaScript', 'C++', 'C#', 'R', 'Go', 'Rust',
                'TypeScript', 'Ruby', 'PHP', 'Swift', 'Kotlin', 'Scala',
                
                # Web Development
                'HTML', 'CSS', 'React', 'Angular', 'Vue.js', 'Node.js',
                'Django', 'Flask', 'FastAPI', 'Express.js', 'Spring Boot',
                
                # Data Science & ML
                'Machine Learning', 'Deep Learning', 'NLP', 'Computer Vision',
                'TensorFlow', 'PyTorch', 'scikit-learn', 'Keras', 'Pandas',
                'NumPy', 'Matplotlib', 'Seaborn', 'Data Analysis',
                'Statistical Modeling', 'Neural Networks', 'CNN', 'RNN',
                'Transformers', 'BERT', 'GPT',
                
                # Databases
                'SQL', 'PostgreSQL', 'MySQL', 'MongoDB', 'Redis',
                'Cassandra', 'DynamoDB', 'Oracle', 'SQLite',
                
                # Cloud & DevOps
                'AWS', 'Azure', 'GCP', 'Docker', 'Kubernetes', 'Jenkins',
                'CI/CD', 'Git', 'GitHub', 'GitLab', 'Linux', 'Terraform',
                
                # Big Data
                'Hadoop', 'Spark', 'Kafka', 'Airflow', 'Hive', 'MapReduce',
                
                # Tools & Technologies
                'Excel', 'Tableau', 'Power BI', 'Jupyter', 'VS Code',
                'IntelliJ', 'Postman', 'Jira', 'Confluence',
                
                # Soft Skills
                'Communication', 'Leadership', 'Problem Solving',
                'Team Collaboration', 'Project Management', 'Agile',
                'Scrum', 'Critical Thinking', 'Time Management'
            ],
            'category': [
                # Corresponding categories for each skill
                'Programming', 'Programming', 'Programming', 'Programming', 
                'Programming', 'Programming', 'Programming', 'Programming',
                'Programming', 'Programming', 'Programming', 'Programming',
                'Programming', 'Programming',
                
                'Web Development', 'Web Development', 'Web Development',
                'Web Development', 'Web Development', 'Web Development',
                'Web Development', 'Web Development', 'Web Development',
                'Web Development', 'Web Development',
                
                'Data Science', 'Data Science', 'Data Science', 'Data Science',
                'Data Science', 'Data Science', 'Data Science', 'Data Science',
                'Data Science', 'Data Science', 'Data Science', 'Data Science',
                'Data Science', 'Data Science', 'Data Science', 'Data Science',
                'Data Science', 'Data Science', 'Data Science', 'Data Science',
                
                'Database', 'Database', 'Database', 'Database', 'Database',
                'Database', 'Database', 'Database', 'Database',
                
                'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps',
                'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps',
                'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps', 'Cloud/DevOps',
                
                'Big Data', 'Big Data', 'Big Data', 'Big Data', 'Big Data',
                'Big Data',
                
                'Tools', 'Tools', 'Tools', 'Tools', 'Tools', 'Tools',
                'Tools', 'Tools', 'Tools',
                
                'Soft Skills', 'Soft Skills', 'Soft Skills', 'Soft Skills',
                'Soft Skills', 'Soft Skills', 'Soft Skills', 'Soft Skills',
                'Soft Skills'
            ]
        }
    
    def _create_skill_categories(self) -> Dict[str, Set[str]]:
        """
        Group skills by category for better organization.
        
        ML Concept: Feature Grouping
        - Related features often have similar predictive power
        - Grouping helps with:
          * Visualization
          * Feature selection
          * Understanding patterns
        
        Returns dictionary: category → set of skills
        """
        categories = {}
        for _, row in self.skills_db.iterrows():
            category = row['category']
            skill = row['skill'].lower()
            
            if category not in categories:
                categories[category] = set()
            categories[category].add(skill)
        
        return categories
    
    def extract_skills(self, text: str) -> List[str]:
        """
        Extract skills from resume text using multiple methods.
        
        Hybrid Approach (Best Practice):
        1. Exact matching (deterministic)
        2. Fuzzy matching (handles typos)
        3. Context-aware matching (NLP)
        
        Why multiple methods?
        - No single method is perfect
        - Ensemble approach → Better coverage
        - Trade-off: Precision vs Recall
        
        Precision: % of detected skills that are correct
        Recall: % of actual skills we detected
        
        Args:
            text: Resume text
            
        Returns:
            List of detected skills
        """
        detected_skills = set()
        
        # Normalize text (lowercase, remove extra spaces)
        # Preprocessing is crucial for matching!
        text_lower = text.lower()
        text_lower = re.sub(r'\s+', ' ', text_lower)
        
        # Method 1: Exact keyword matching
        # Fast, deterministic, but misses variations
        for skill in self.all_skills:
            # Use word boundaries to avoid partial matches
            # E.g., "Java" shouldn't match "JavaScript"
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower):
                detected_skills.add(skill.title())
        
        # Method 2: Synonym and variation matching
        # Handle common variations
        variations = self._get_skill_variations()
        for canonical, variants in variations.items():
            for variant in variants:
                pattern = r'\b' + re.escape(variant) + r'\b'
                if re.search(pattern, text_lower):
                    detected_skills.add(canonical)
        
        # Method 3: spaCy NER for tech terms
        # Use NER to find technology mentions
        doc = self.nlp(text)
        for ent in doc.ents:
            # ORG entities often include tech companies/tools
            # PRODUCT entities are technologies
            if ent.label_ in ['ORG', 'PRODUCT']:
                skill_candidate = ent.text.lower()
                if skill_candidate in self.all_skills:
                    detected_skills.add(skill_candidate.title())
        
        return sorted(list(detected_skills))
    
    def _get_skill_variations(self) -> Dict[str, List[str]]:
        """
        Map skill variations to canonical names.
        
        Why needed:
        - Same skill, different names: "ML" vs "Machine Learning"
        - Abbreviations: "NLP" vs "Natural Language Processing"
        - Typos and variants: "Tensorflow" vs "TensorFlow"
        
        This improves recall (finding more matches).
        
        In production: Learn these mappings from data
        """
        return {
            'Machine Learning': ['ml', 'machine learning', 'machine-learning'],
            'Deep Learning': ['dl', 'deep learning', 'deeplearning'],
            'Natural Language Processing': ['nlp', 'natural language processing'],
            'TensorFlow': ['tensorflow', 'tensor flow'],
            'PyTorch': ['pytorch', 'torch'],
            'scikit-learn': ['sklearn', 'scikit learn', 'scikit-learn'],
            'JavaScript': ['js', 'javascript', 'java script'],
            'TypeScript': ['ts', 'typescript'],
            'PostgreSQL': ['postgres', 'postgresql', 'psql'],
            'MongoDB': ['mongo', 'mongodb', 'mongo db'],
            'Amazon Web Services': ['aws', 'amazon web services'],
            'Google Cloud Platform': ['gcp', 'google cloud'],
            'Node.js': ['nodejs', 'node', 'node js']
        }
    
    def categorize_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        Group detected skills by category.
        
        ML Concept: Feature Engineering
        - Raw skills → Categorized skills
        - Adds structure to unstructured data
        - Helps models understand relationships
        
        Args:
            skills: List of skill names
            
        Returns:
            Dictionary: category → list of skills in that category
        """
        categorized = {}
        
        skills_lower = [s.lower() for s in skills]
        
        for category, category_skills in self.skill_categories.items():
            # Find intersection: skills in both resume and this category
            matching_skills = set(skills_lower) & category_skills
            
            if matching_skills:
                # Convert back to title case for display
                categorized[category] = [s.title() for s in matching_skills]
        
        return categorized
    
    def calculate_skill_strength(self, text: str, skill: str) -> float:
        """
        Calculate how strongly a skill is represented.
        
        ML Concept: Feature Importance / Weight
        
        Factors considered:
        1. Frequency: How many times mentioned
        2. Context: Mentioned in "Skills" section vs body
        3. Proficiency indicators: "Expert in", "3 years of"
        
        This creates a weighted feature instead of binary (yes/no).
        More information → Better predictions!
        
        Returns:
            Float between 0-1 indicating skill strength
        """
        text_lower = text.lower()
        skill_lower = skill.lower()
        
        # Count occurrences
        frequency = len(re.findall(r'\b' + re.escape(skill_lower) + r'\b', text_lower))
        
        # Check if in skills section (weighted higher)
        in_skills_section = 'skills' in text_lower and skill_lower in text_lower.split('skills')[1].split('\n')[0:5]
        
        # Check for proficiency indicators
        proficiency_words = ['expert', 'advanced', 'proficient', 'experienced', 'years']
        has_proficiency = any(word in text_lower for word in proficiency_words)
        
        # Calculate score (weighted combination)
        score = min(frequency * 0.3 + (0.4 if in_skills_section else 0) + (0.3 if has_proficiency else 0), 1.0)
        
        return score
    
    def suggest_related_skills(self, detected_skills: List[str]) -> List[str]:
        """
        Suggest skills related to detected ones.
        
        ML Concept: Collaborative Filtering / Association Rules
        
        Logic:
        "People who have Python often have pandas"
        "If you know React, you might like TypeScript"
        
        This is similar to:
        - Amazon's "People who bought X also bought Y"
        - Netflix's "If you liked A, watch B"
        
        In production: Learn from millions of resumes
        Here: Use predefined rules
        """
        suggestions = set()
        
        skill_relationships = {
            'Python': ['pandas', 'NumPy', 'scikit-learn', 'Django'],
            'Machine Learning': ['Python', 'TensorFlow', 'scikit-learn'],
            'React': ['JavaScript', 'TypeScript', 'Node.js'],
            'SQL': ['PostgreSQL', 'MySQL', 'Database'],
            'AWS': ['Docker', 'Kubernetes', 'CI/CD'],
            'Data Analysis': ['Python', 'SQL', 'Excel', 'Tableau']
        }
        
        for skill in detected_skills:
            if skill in skill_relationships:
                suggestions.update(skill_relationships[skill])
        
        # Remove skills already detected
        suggestions = suggestions - set(s.lower() for s in detected_skills)
        
        return list(suggestions)[:5]  # Return top 5


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Test the skill extractor
    sample_text = """
    SKILLS
    Python, Machine Learning, TensorFlow, SQL, AWS, React
    
    EXPERIENCE
    Data Scientist with 3 years of experience in Python and ML.
    Expert in TensorFlow and PyTorch for deep learning projects.
    Proficient in SQL and database management.
    """
    
    extractor = SkillExtractor()
    
    # Extract skills
    skills = extractor.extract_skills(sample_text)
    print("Detected Skills:", skills)
    
    # Categorize skills
    categorized = extractor.categorize_skills(skills)
    print("\nCategorized Skills:")
    for category, skill_list in categorized.items():
        print(f"  {category}: {skill_list}")
    
    # Suggest related skills
    suggestions = extractor.suggest_related_skills(skills)
    print("\nSuggested Skills to Learn:", suggestions)
