#!/usr/bin/env python3
"""
Extract and analyze data from Traffic Crash Severity Report PDF
"""
import PyPDF2
import re
import json

def extract_pdf_text(pdf_path):
    """Extract all text from PDF"""
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
    return text

def analyze_pdf_structure(text):
    """Analyze the structure and content of the PDF"""
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    print("=" * 80)
    print("PDF CONTENT ANALYSIS")
    print("=" * 80)
    print(f"\nTotal lines: {len(lines)}")
    print(f"\nFirst 100 lines:\n")
    for i, line in enumerate(lines[:100], 1):
        print(f"{i:3d}: {line}")
    
    print("\n" + "=" * 80)
    print("SEARCHING FOR DATA PATTERNS")
    print("=" * 80)
    
    # Look for common data indicators
    data_indicators = ['crash', 'severity', 'injury', 'fatal', 'property', 'damage',
                      'weather', 'road', 'condition', 'time', 'date', 'location',
                      'vehicle', 'driver', 'age', 'speed', 'alcohol']
    
    for indicator in data_indicators:
        matches = [i for i, line in enumerate(lines) if indicator.lower() in line.lower()]
        if matches:
            print(f"\n'{indicator}' found in {len(matches)} lines:")
            for idx in matches[:5]:  # Show first 5 matches
                print(f"  Line {idx}: {lines[idx][:100]}")
    
    return lines

if __name__ == "__main__":
    pdf_path = "/vercel/sandbox/uploads/Traffic_Crash_Severity_Report.pdf"
    
    print("Extracting PDF content...")
    text = extract_pdf_text(pdf_path)
    
    print(f"\nTotal characters extracted: {len(text)}")
    
    # Analyze structure
    lines = analyze_pdf_structure(text)
    
    # Save full text for reference
    with open('/vercel/sandbox/pdf_content.txt', 'w') as f:
        f.write(text)
    
    print("\n" + "=" * 80)
    print("Full PDF text saved to: pdf_content.txt")
    print("=" * 80)
