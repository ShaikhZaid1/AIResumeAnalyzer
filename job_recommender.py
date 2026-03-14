# job_recommender.py - Job Recommendation System
"""
This module implements a recommendation system for job roles.

ML Concepts:
- Collaborative Filtering concepts
- Similarity measures (Jaccard, Cosine)
- Ranking algorithms
- Feature matching
- Recommendation systems

This is a Content-Based Filtering approach:
We match user features (skills) with item features (job requirements)
"""

from typing import List, Dict
import pandas as pd

class JobRecommender:
    """
    Recommends jobs based on detected skills.
    
    ML Concept: Recommendation System
    
    Types of Recommendation Systems:
    1. Content-Based: Match user profile with item features (we use this)
    2. Collaborative Filtering: "Users like you also liked..."
    3. Hybrid: Combination of both
    
    Our approach:
    - Compare resume skills with job requirements
    - Calculate similarity score
    - Rank jobs by relevance
    """
    
    def __init__(self):
        """
        Initialize recommender with job database.
        
        In production:
        - Load from database
        - Update regularly from job postings
        - Use web scraping or APIs (LinkedIn, Indeed)
        
        Here: Use predefined job profiles
        """
        self.jobs_database = self._create_jobs_database()
    
    def _create_jobs_database(self) -> List[Dict]:
        """
        Create comprehensive job profiles.
        
        Each job has:
        - title: Job name
        - required_skills: Must-have skills
        - preferred_skills: Nice-to-have skills
        - description: Job description
        - salary_range: Expected compensation
        - experience_level: Entry/Mid/Senior
        
        This is our "item catalog" in recommendation systems.
        Real systems have thousands of jobs.
        """
        return [
            {
                'title': 'Data Scientist',
                'required_skills': [
                    'Python', 'Machine Learning', 'Statistics',
                    'SQL', 'Data Analysis', 'Pandas', 'NumPy'
                ],
                'preferred_skills': [
                    'Deep Learning', 'TensorFlow', 'PyTorch',
                    'R', 'Tableau', 'Big Data', 'Spark'
                ],
                'description': 'Analyze complex data sets and build predictive models to drive business decisions.',
                'salary_range': '$90k - $150k',
                'experience_level': 'Mid to Senior'
            },
            {
                'title': 'Machine Learning Engineer',
                'required_skills': [
                    'Python', 'Machine Learning', 'Deep Learning',
                    'TensorFlow', 'PyTorch', 'scikit-learn', 'SQL'
                ],
                'preferred_skills': [
                    'Kubernetes', 'Docker', 'AWS', 'MLOps',
                    'Spark', 'Computer Vision', 'NLP'
                ],
                'description': 'Design and implement machine learning systems and production ML pipelines.',
                'salary_range': '$100k - $170k',
                'experience_level': 'Mid to Senior'
            },
            {
                'title': 'Data Analyst',
                'required_skills': [
                    'SQL', 'Excel', 'Data Analysis',
                    'Python', 'Tableau', 'Statistics'
                ],
                'preferred_skills': [
                    'R', 'Power BI', 'Pandas', 'Data Visualization',
                    'Business Intelligence'
                ],
                'description': 'Extract insights from data and create reports for business stakeholders.',
                'salary_range': '$60k - $95k',
                'experience_level': 'Entry to Mid'
            },
            {
                'title': 'Full Stack Developer',
                'required_skills': [
                    'JavaScript', 'HTML', 'CSS', 'React',
                    'Node.js', 'SQL', 'Git'
                ],
                'preferred_skills': [
                    'TypeScript', 'MongoDB', 'AWS',
                    'Docker', 'CI/CD', 'Testing'
                ],
                'description': 'Build end-to-end web applications including frontend and backend.',
                'salary_range': '$80k - $130k',
                'experience_level': 'Mid'
            },
            {
                'title': 'Backend Developer',
                'required_skills': [
                    'Python', 'Java', 'SQL', 'API Design',
                    'Git', 'Linux'
                ],
                'preferred_skills': [
                    'Docker', 'Kubernetes', 'AWS',
                    'Microservices', 'Redis', 'PostgreSQL'
                ],
                'description': 'Develop server-side logic, databases, and APIs for web applications.',
                'salary_range': '$85k - $140k',
                'experience_level': 'Mid to Senior'
            },
            {
                'title': 'DevOps Engineer',
                'required_skills': [
                    'Linux', 'Docker', 'Kubernetes',
                    'CI/CD', 'Git', 'AWS'
                ],
                'preferred_skills': [
                    'Terraform', 'Ansible', 'Jenkins',
                    'Python', 'Monitoring', 'Security'
                ],
                'description': 'Automate and optimize deployment pipelines and infrastructure.',
                'salary_range': '$95k - $150k',
                'experience_level': 'Mid to Senior'
            },
            {
                'title': 'NLP Engineer',
                'required_skills': [
                    'Python', 'NLP', 'Machine Learning',
                    'Deep Learning', 'Transformers', 'PyTorch'
                ],
                'preferred_skills': [
                    'BERT', 'GPT', 'spaCy', 'Hugging Face',
                    'TensorFlow', 'Linguistics'
                ],
                'description': 'Build systems that understand and generate human language.',
                'salary_range': '$100k - $160k',
                'experience_level': 'Mid to Senior'
            },
            {
                'title': 'Cloud Architect',
                'required_skills': [
                    'AWS', 'Cloud Architecture', 'Kubernetes',
                    'Docker', 'Networking', 'Security'
                ],
                'preferred_skills': [
                    'Azure', 'GCP', 'Terraform',
                    'Serverless', 'Cost Optimization'
                ],
                'description': 'Design and implement cloud infrastructure and migration strategies.',
                'salary_range': '$120k - $180k',
                'experience_level': 'Senior'
            }
        ]
    
    def recommend_jobs(self, user_skills: List[str], top_n: int = 5) -> List[Dict]:
        """
        Recommend jobs based on user skills.
        
        ML Concept: Similarity-Based Ranking
        
        Algorithm:
        1. For each job:
           a. Calculate similarity between user skills and job requirements
           b. Compute match score
        2. Rank jobs by score
        3. Return top N jobs
        
        Similarity Measure: Jaccard Index
        Formula: |A ∩ B| / |A ∪ B|
        Where:
        - A = user skills
        - B = job required skills
        - ∩ = intersection (common skills)
        - ∪ = union (all unique skills)
        
        Example:
        User: {Python, SQL, ML}
        Job: {Python, SQL, ML, DL}
        Jaccard = 3/4 = 0.75 = 75% match
        
        Alternative measures:
        - Cosine Similarity: Better for high-dimensional data
        - Euclidean Distance: Geometric distance
        - Weighted scores: Give more weight to critical skills
        
        Args:
            user_skills: List of skills from resume
            top_n: Number of recommendations to return
            
        Returns:
            List of recommended jobs with match scores
        """
        # Normalize skills (lowercase for comparison)
        user_skills_lower = set(s.lower() for s in user_skills)
        
        recommendations = []
        
        for job in self.jobs_database:
            # Calculate match score
            score_data = self._calculate_match_score(
                user_skills_lower,
                job
            )
            
            # Create recommendation object
            recommendation = {
                'title': job['title'],
                'match_percentage': score_data['match_percentage'],
                'matched_skills': score_data['matched_skills'],
                'missing_skills': score_data['missing_skills'],
                'description': job['description'],
                'salary_range': job['salary_range'],
                'experience_level': job['experience_level'],
                'raw_score': score_data['raw_score']
            }
            
            recommendations.append(recommendation)
        
        # Sort by match percentage (descending)
        # This is the ranking step
        recommendations.sort(key=lambda x: x['match_percentage'], reverse=True)
        
        # Return top N
        return recommendations[:top_n]
    
    def _calculate_match_score(self, user_skills: set, job: Dict) -> Dict:
        """
        Calculate how well user skills match job requirements.
        
        Scoring Strategy:
        1. Required skills: Higher weight (must-have)
        2. Preferred skills: Lower weight (nice-to-have)
        3. Combine for overall score
        
        This is a weighted scoring system:
        - Each skill type has different importance
        - More realistic than simple counting
        
        ML Concept: Feature Weighting
        Not all features are equally important!
        
        Returns dict with:
        - match_percentage: 0-100 score
        - matched_skills: Skills user has
        - missing_skills: Skills user needs
        - raw_score: Unscaled score
        """
        # Normalize job skills
        required = set(s.lower() for s in job['required_skills'])
        preferred = set(s.lower() for s in job.get('preferred_skills', []))
        
        # Find matches
        matched_required = user_skills & required
        matched_preferred = user_skills & preferred
        
        # Find missing skills
        missing_required = required - user_skills
        missing_preferred = preferred - user_skills
        
        # Calculate weighted score
        # Required skills worth 70%, preferred worth 30%
        required_weight = 0.7
        preferred_weight = 0.3
        
        # Avoid division by zero
        required_score = (len(matched_required) / len(required) * required_weight) if required else 0
        preferred_score = (len(matched_preferred) / len(preferred) * preferred_weight) if preferred else 0
        
        # Total score (0 to 1)
        raw_score = required_score + preferred_score
        
        # Convert to percentage
        match_percentage = raw_score * 100
        
        return {
            'match_percentage': match_percentage,
            'matched_skills': sorted([s.title() for s in (matched_required | matched_preferred)]),
            'missing_skills': sorted([s.title() for s in (missing_required | missing_preferred)]),
            'raw_score': raw_score
        }
    
    def calculate_jaccard_similarity(self, set_a: set, set_b: set) -> float:
        """
        Calculate Jaccard similarity coefficient.
        
        ML Concept: Jaccard Index
        
        Mathematical definition:
        J(A,B) = |A ∩ B| / |A ∪ B|
        
        Properties:
        - Range: 0 to 1
        - 0 = No overlap
        - 1 = Identical sets
        - Symmetric: J(A,B) = J(B,A)
        
        Use cases:
        - Set similarity
        - Document similarity
        - Recommendation systems
        - Clustering
        
        Advantages:
        - Simple to understand
        - Fast to compute
        - Works well for sets
        
        Disadvantages:
        - Doesn't consider frequency
        - Treats all items equally
        - Not ideal for high-dimensional data
        
        Example:
        A = {Python, SQL, ML}
        B = {Python, SQL, Java}
        Intersection = {Python, SQL} = 2 items
        Union = {Python, SQL, ML, Java} = 4 items
        Jaccard = 2/4 = 0.5
        """
        if not set_a and not set_b:
            return 0.0
        
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_cosine_similarity(self, skills_a: List[str], skills_b: List[str]) -> float:
        """
        Calculate cosine similarity between two skill sets.
        
        ML Concept: Cosine Similarity
        
        Formula:
        cos(θ) = (A · B) / (||A|| × ||B||)
        
        Where:
        - A · B = dot product
        - ||A|| = magnitude of vector A
        - θ = angle between vectors
        
        Steps:
        1. Create vocabulary (all unique skills)
        2. Convert skill lists to binary vectors
        3. Calculate dot product
        4. Calculate magnitudes
        5. Divide dot product by product of magnitudes
        
        Properties:
        - Range: -1 to 1 (but 0 to 1 for binary vectors)
        - 0 = Orthogonal (no similarity)
        - 1 = Identical direction
        
        Advantages over Jaccard:
        - Better for high-dimensional data
        - Considers vector magnitude
        - Widely used in NLP (TF-IDF, embeddings)
        
        Example:
        A = {Python, SQL}
        B = {Python, SQL, ML}
        
        Vocabulary = {Python, SQL, ML}
        Vector A = [1, 1, 0]
        Vector B = [1, 1, 1]
        
        Dot product = 1×1 + 1×1 + 0×1 = 2
        ||A|| = sqrt(1² + 1² + 0²) = sqrt(2) ≈ 1.41
        ||B|| = sqrt(1² + 1² + 1²) = sqrt(3) ≈ 1.73
        
        Cosine = 2 / (1.41 × 1.73) ≈ 0.82
        """
        # Create vocabulary (all unique skills)
        all_skills = list(set(skills_a + skills_b))
        
        # Create binary vectors
        vector_a = [1 if skill in skills_a else 0 for skill in all_skills]
        vector_b = [1 if skill in skills_b else 0 for skill in all_skills]
        
        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
        
        # Calculate magnitudes
        magnitude_a = sum(a * a for a in vector_a) ** 0.5
        magnitude_b = sum(b * b for b in vector_b) ** 0.5
        
        # Avoid division by zero
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0
        
        # Calculate cosine similarity
        return dot_product / (magnitude_a * magnitude_b)
    
    def get_learning_path(self, current_skills: List[str], target_job: str) -> Dict:
        """
        Generate a learning path for a target job.
        
        ML Concept: Path Planning / Sequential Recommendation
        
        This answers: "What should I learn next?"
        
        Strategy:
        1. Identify skill gaps
        2. Prioritize by:
           - Fundamental skills first (e.g., Python before TensorFlow)
           - Most common skills in industry
           - Estimated learning time
        3. Group related skills
        
        In production:
        - Use skill dependency graphs
        - Analyze millions of career transitions
        - Personalize based on learning speed
        
        Returns:
            Learning path with prioritized skills
        """
        # Find target job
        target_job_data = None
        for job in self.jobs_database:
            if job['title'].lower() == target_job.lower():
                target_job_data = job
                break
        
        if not target_job_data:
            return {'error': 'Job not found'}
        
        # Calculate missing skills
        user_skills_lower = set(s.lower() for s in current_skills)
        required = set(s.lower() for s in target_job_data['required_skills'])
        preferred = set(s.lower() for s in target_job_data.get('preferred_skills', []))
        
        missing_required = required - user_skills_lower
        missing_preferred = preferred - user_skills_lower
        
        # Define skill priorities (simplified)
        # In production: Learn from data
        fundamental_skills = {'python', 'sql', 'git', 'linux', 'javascript'}
        
        # Prioritize fundamental skills
        priority_1 = [s.title() for s in missing_required if s in fundamental_skills]
        priority_2 = [s.title() for s in missing_required if s not in fundamental_skills]
        priority_3 = [s.title() for s in missing_preferred]
        
        return {
            'target_job': target_job,
            'total_skills_needed': len(missing_required) + len(missing_preferred),
            'learning_path': {
                'Phase 1 - Fundamentals': priority_1,
                'Phase 2 - Core Skills': priority_2,
                'Phase 3 - Advanced/Optional': priority_3
            },
            'estimated_time': f"{len(missing_required) * 2} - {len(missing_required) * 4} months"
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Test the recommender
    user_skills = ['Python', 'SQL', 'Machine Learning', 'Pandas', 'Git']
    
    recommender = JobRecommender()
    
    # Get recommendations
    recommendations = recommender.recommend_jobs(user_skills, top_n=3)
    
    print("=" * 60)
    print("JOB RECOMMENDATIONS")
    print("=" * 60)
    
    for idx, job in enumerate(recommendations, 1):
        print(f"\n{idx}. {job['title']} - {job['match_percentage']:.1f}% Match")
        print(f"   Salary: {job['salary_range']}")
        print(f"   Matched Skills: {', '.join(job['matched_skills'])}")
        print(f"   Missing Skills: {', '.join(job['missing_skills'])}")
    
    # Get learning path
    print("\n" + "=" * 60)
    print("LEARNING PATH")
    print("=" * 60)
    
    learning_path = recommender.get_learning_path(user_skills, 'Data Scientist')
    
    print(f"\nTarget: {learning_path['target_job']}")
    print(f"Skills to learn: {learning_path['total_skills_needed']}")
    print(f"Estimated time: {learning_path['estimated_time']}")
    
    for phase, skills in learning_path['learning_path'].items():
        if skills:
            print(f"\n{phase}:")
            for skill in skills:
                print(f"  - {skill}")
