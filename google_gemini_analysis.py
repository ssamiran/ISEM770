# Google Gemini LLM Integration with PDF Data
# Analysis of Best Selling Music Records

# =============================================================================
# 1. INSTALL DEPENDENCIES (run this in terminal first)
# pip install google-genai
# =============================================================================

# =============================================================================
# 2. IMPORT REQUIRED LIBRARIES
# =============================================================================
from google import genai
from google.genai import types
import pathlib
import os

# =============================================================================
# 3. INITIALIZE GEMINI CLIENT
# =============================================================================
print("Initializing Gemini client...")
client = genai.Client()
print("Client initialized successfully!")

# =============================================================================
# 4. LOAD PDF FILE
# =============================================================================
print("\n" + "="*50)
print("LOADING PDF FILE")
print("="*50)

# Load the best selling music records PDF from the data folder
pdf_path = pathlib.Path('data/best_selling.pdf')

# Verify the file exists
if pdf_path.exists():
    print(f"PDF file found: {pdf_path}")
    print(f"File size: {pdf_path.stat().st_size / (1024*1024):.2f} MB")
else:
    print(f"Error: PDF file not found at {pdf_path}")
    exit(1)

# =============================================================================
# 5. DOCUMENT SUMMARY ANALYSIS
# =============================================================================
print("\n" + "="*50)
print("DOCUMENT SUMMARY ANALYSIS")
print("="*50)

# Generate a summary of the document
prompt = "Summarize this document about best selling music records. Focus on the key findings and main themes."

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=[
        types.Part.from_bytes(
            data=pdf_path.read_bytes(),
            mime_type='application/pdf',
        ),
        prompt
    ]
)

print("=== DOCUMENT SUMMARY ===")
print(response.text)

# =============================================================================
# 6. TOP ARTISTS AND ALBUMS ANALYSIS
# =============================================================================
print("\n" + "="*50)
print("TOP ARTISTS AND ALBUMS ANALYSIS")
print("="*50)

# Analyze top artists and albums mentioned in the document
prompt = "Based on this document about best selling music records, identify and list the top 10 best-selling artists or albums mentioned. Include sales figures if available and organize them in order of popularity or sales numbers."

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=[
        types.Part.from_bytes(
            data=pdf_path.read_bytes(),
            mime_type='application/pdf',
        ),
        prompt
    ]
)

print("=== TOP ARTISTS AND ALBUMS ===")
print(response.text)

# =============================================================================
# 7. MUSIC INDUSTRY TRENDS ANALYSIS
# =============================================================================
print("\n" + "="*50)
print("MUSIC INDUSTRY TRENDS ANALYSIS")
print("="*50)

# Analyze trends and patterns in the music industry based on the document
prompt = "Analyze the trends and patterns in the music industry based on this best selling records document. What genres dominate? Are there any time periods that show particularly high sales? What factors contribute to an album or artist becoming a best-seller?"

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=[
        types.Part.from_bytes(
            data=pdf_path.read_bytes(),
            mime_type='application/pdf',
        ),
        prompt
    ]
)

print("=== MUSIC INDUSTRY TRENDS ===")
print(response.text)

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print("="*50) 