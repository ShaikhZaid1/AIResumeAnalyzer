# app.py - Main Streamlit Application
"""
AI Resume Analyzer & Job Recommendation System

This is the frontend interface where users interact with the system.
Streamlit creates a web interface without writing HTML/CSS/JavaScript.

Key Concepts:
- File upload handling
- Text extraction from documents
- Integration of ML/NLP components
- Interactive UI design
"""

import streamlit as st
import pandas as pd
from resume_parser import ResumeParser
from skill_extractor import SkillExtractor
from job_recommender import JobRecommender
import os

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# ============================================================================
# INITIALIZE COMPONENTS
# ============================================================================

# Cache these objects to avoid reloading on every interaction
# @st.cache_resource keeps the object in memory across reruns
@st.cache_resource
def load_components():
    """
    Initialize all ML/NLP components
    
    Why we cache this:
    - Loading spaCy models is expensive (takes time)
    - We only need to load once per session
    - Improves app performance significantly
    """
    parser = ResumeParser()
    extractor = SkillExtractor()
    recommender = JobRecommender()
    return parser, extractor, recommender

# Load components
parser, extractor, recommender = load_components()

# ============================================================================
# HEADER SECTION
# ============================================================================

st.title("📄 AI Resume Analyzer & Job Recommendation System")
st.markdown("""
### 🎯 What this system does:
- 📤 **Upload** your resume (PDF or DOCX)
- 🔍 **Analyze** your skills using NLP
- 💼 **Recommend** suitable job roles
- 📊 **Identify** skill gaps for your target roles
""")

st.markdown("---")

# ============================================================================
# FILE UPLOAD SECTION
# ============================================================================

st.header("1️⃣ Upload Your Resume")

# File uploader widget
# accept_multiple_files=False means only one file at a time
uploaded_file = st.file_uploader(
    "Choose your resume (PDF or DOCX)",
    type=['pdf', 'docx'],
    help="Upload your resume in PDF or Word format"
)

# ============================================================================
# MAIN PROCESSING LOGIC
# ============================================================================

if uploaded_file is not None:
    # Display file info
    st.success(f"✅ File uploaded: {uploaded_file.name}")
    
    # Create two columns for better layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🔄 Processing Resume...")
    
    with col2:
        # Show file size
        file_size = uploaded_file.size / 1024  # Convert to KB
        st.info(f"File size: {file_size:.2f} KB")
    
    # ========================================================================
    # STEP 1: EXTRACT TEXT FROM RESUME
    # ========================================================================
    
    with st.spinner("Extracting text from resume..."):
        """
        ML Concept: Text Extraction
        
        Before we can apply NLP, we need raw text.
        Different file formats require different extraction methods:
        - PDF: Uses PyPDF2 or pdfplumber
        - DOCX: Uses python-docx
        
        This is preprocessing - getting data into usable format.
        """
        resume_text = parser.extract_text(uploaded_file)
    
    if resume_text:
        # Show extracted text in an expandable section
        with st.expander("📄 View Extracted Text"):
            st.text_area("Resume Content", resume_text, height=200)
        
        # ====================================================================
        # STEP 2: PARSE RESUME SECTIONS
        # ====================================================================
        
        st.markdown("---")
        st.header("2️⃣ Resume Analysis")
        
        with st.spinner("Parsing resume sections..."):
            """
            NLP Concept: Named Entity Recognition (NER) & Pattern Matching
            
            We use spaCy to:
            1. Identify sections (Skills, Education, Experience)
            2. Extract specific information from each section
            3. Structure unstructured text data
            
            This is called Information Extraction in NLP.
            """
            parsed_data = parser.parse_resume(resume_text)
        
        # Display parsed sections
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("📧 Email", parsed_data.get('email', 'Not found'))
            st.metric("📞 Phone", parsed_data.get('phone', 'Not found'))
        
        with col2:
            education = parsed_data.get('education', [])
            st.metric("🎓 Education Entries", len(education))
            if education:
                st.write("**Degrees:**")
                for edu in education[:3]:  # Show first 3
                    st.write(f"- {edu}")
        
        with col3:
            experience = parsed_data.get('experience', [])
            st.metric("💼 Experience Entries", len(experience))
            if experience:
                st.write("**Roles:**")
                for exp in experience[:3]:  # Show first 3
                    st.write(f"- {exp}")
        
        # ====================================================================
        # STEP 3: EXTRACT SKILLS
        # ====================================================================
        
        st.markdown("---")
        st.header("3️⃣ Skill Extraction")
        
        with st.spinner("Extracting skills using NLP..."):
            """
            ML Concept: Feature Extraction
            
            Skills are the "features" we use for job matching.
            We use multiple NLP techniques:
            
            1. Entity Recognition: spaCy identifies skill-like entities
            2. Keyword Matching: Match against known skill database
            3. Context Analysis: Understand skill mentions in context
            
            This combines rule-based and statistical approaches.
            """
            detected_skills = extractor.extract_skills(resume_text)
        
        if detected_skills:
            st.success(f"✅ Found {len(detected_skills)} skills!")
            
            # Display skills in columns
            st.subheader("🎯 Detected Skills")
            
            # Group skills by category for better visualization
            skill_categories = extractor.categorize_skills(detected_skills)
            
            # Create columns for each category
            categories = list(skill_categories.keys())
            if len(categories) > 0:
                cols = st.columns(min(len(categories), 3))
                
                for idx, (category, skills) in enumerate(skill_categories.items()):
                    with cols[idx % 3]:
                        st.markdown(f"**{category}**")
                        for skill in skills:
                            st.markdown(f"- {skill}")
            
            # Also show all skills as pills
            st.markdown("**All Skills:**")
            skill_pills = " ".join([f"`{skill}`" for skill in detected_skills])
            st.markdown(skill_pills)
        else:
            st.warning("⚠️ No skills detected. Try uploading a more detailed resume.")
        
        # ====================================================================
        # STEP 4: JOB RECOMMENDATION
        # ====================================================================
        
        st.markdown("---")
        st.header("4️⃣ Job Recommendations")
        
        if detected_skills:
            with st.spinner("Analyzing job matches..."):
                """
                ML Concept: Similarity Matching & Recommendation System
                
                This is a simple recommendation system that:
                1. Compares resume skills with job requirements
                2. Calculates match percentage (similarity score)
                3. Ranks jobs by relevance
                
                More advanced systems use:
                - Cosine similarity
                - TF-IDF vectors
                - Neural embeddings
                
                We use Jaccard similarity: 
                similarity = (skills_in_common) / (total_unique_skills)
                """
                recommendations = recommender.recommend_jobs(detected_skills)
            
            if recommendations:
                st.success(f"✅ Found {len(recommendations)} matching roles!")
                
                # Display recommendations
                for idx, job in enumerate(recommendations, 1):
                    with st.expander(
                        f"{idx}. {job['title']} - {job['match_percentage']:.1f}% Match",
                        expanded=(idx == 1)  # Expand first one
                    ):
                        # Match percentage with progress bar
                        st.progress(job['match_percentage'] / 100)
                        
                        # Matched skills
                        st.markdown("**✅ Your Matching Skills:**")
                        matched = " ".join([f"`{s}`" for s in job['matched_skills']])
                        st.markdown(matched)
                        
                        # Missing skills
                        if job['missing_skills']:
                            st.markdown("**❌ Skills to Learn:**")
                            missing = " ".join([f"`{s}`" for s in job['missing_skills']])
                            st.markdown(missing)
                            
                            # Skill gap analysis
                            st.info(
                                f"📚 Learn {len(job['missing_skills'])} more skills "
                                f"to increase your match to 100%!"
                            )
                        else:
                            st.success("🎉 You have all required skills for this role!")
                        
                        # Job description
                        st.markdown("**📋 Role Description:**")
                        st.write(job.get('description', 'N/A'))
                        
                        # Salary estimate (if available)
                        if 'salary_range' in job:
                            st.markdown(f"**💰 Salary Range:** {job['salary_range']}")
            else:
                st.warning("⚠️ No matching jobs found. Try gaining more skills!")
        
        # ====================================================================
        # STEP 5: SKILL GAP ANALYSIS
        # ====================================================================
        
        st.markdown("---")
        st.header("5️⃣ Skill Gap Analysis")
        
        if detected_skills and recommendations:
            # Allow user to select a target role
            job_titles = [job['title'] for job in recommendations]
            target_role = st.selectbox(
                "Select your target role:",
                job_titles
            )
            
            # Find selected job
            selected_job = next(
                (job for job in recommendations if job['title'] == target_role),
                None
            )
            
            if selected_job:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("✅ Skills You Have")
                    for skill in selected_job['matched_skills']:
                        st.success(f"✓ {skill}")
                
                with col2:
                    st.subheader("📚 Skills to Learn")
                    if selected_job['missing_skills']:
                        for skill in selected_job['missing_skills']:
                            st.error(f"✗ {skill}")
                    else:
                        st.success("🎉 No skills missing!")
                
                # Learning path suggestion
                if selected_job['missing_skills']:
                    st.markdown("---")
                    st.subheader("🎓 Suggested Learning Path")
                    st.info(
                        f"To become a **{target_role}**, focus on learning these "
                        f"{len(selected_job['missing_skills'])} skills in order of priority."
                    )
                    
                    # Priority ranking (simplified)
                    for idx, skill in enumerate(selected_job['missing_skills'], 1):
                        st.write(f"{idx}. **{skill}** - Priority: {'High' if idx <= 3 else 'Medium'}")

# ============================================================================
# SIDEBAR - ADDITIONAL INFO
# ============================================================================

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    ### How it works:
    
    1. **Text Extraction**
       - Extracts text from PDF/DOCX
       
    2. **NLP Processing**
       - Uses spaCy for parsing
       - Identifies skills, education, experience
       
    3. **Skill Matching**
       - Compares with job database
       - Calculates match percentage
       
    4. **Recommendations**
       - Suggests suitable roles
       - Identifies skill gaps
    
    ### Technologies:
    - 🐍 Python
    - 🧠 spaCy (NLP)
    - 📊 pandas
    - 🎨 Streamlit
    """)
    
    st.markdown("---")
    st.markdown("### 💡 Tips for Better Results")
    st.info("""
    - Include a clear Skills section
    - List programming languages
    - Mention frameworks/tools
    - Add project experience
    - Use industry-standard terms
    """)
    
    st.markdown("---")
    st.markdown("**Built for learning ML & NLP**")
    st.caption("© 2026 - Educational Project")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Made with ❤️ for learning Machine Learning & NLP</p>
    <p>This project demonstrates: NLP, Text Processing, Recommendation Systems, and Web Development</p>
</div>
""", unsafe_allow_html=True)
