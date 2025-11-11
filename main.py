import google.generativeai as genai
from dotenv import load_dotenv, find_dotenv
import os
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pdf2image import convert_from_bytes
try:
    import fitz  # PyMuPDF (no Poppler needed)
except Exception:
    fitz = None
try:
    from openai import OpenAI  # optional; we primarily use REST below to avoid proxy issues
    openai_available = True
except Exception:
    openai_available = False
    OpenAI = None
import pytesseract
from PIL import Image
import io, json, re
from collections import defaultdict


# Load environment variables
load_dotenv(find_dotenv())

# AI Provider Configuration - Choose between 'gemini' or 'openai'
AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()  # Default to gemini

# Initialize AI providers
if AI_PROVIDER == "openai":
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found in environment variables")
    print("🤖 Using OpenAI API")
else:
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️ Warning: GOOGLE_API_KEY not found. AI features may not work.")
    print("🤖 Using Google Gemini API")

# Optional: Poppler path for PDF to image conversion (Windows)
POPPLER_PATH = os.getenv("POPPLER_PATH")  # e.g., C:\\Program Files\\poppler-24.08.0\\Library\\bin

# OCR path: set Windows path if on Windows; otherwise rely on system PATH (e.g., /usr/bin/tesseract in Docker/Linux)
if os.name == "nt":
    windows_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(windows_tesseract):
        pytesseract.pytesseract.tesseract_cmd = windows_tesseract

# Initialize FastAPI
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load curriculum
try:
    with open("curriculum.json", "r") as f:
        curriculum = json.load(f)
except FileNotFoundError:
    raise RuntimeError("curriculum.json file not found.")

# Serve homepage
@app.get("/")
async def serve_home():
    return FileResponse("static/index.html")


# Analyzer endpoint
@app.post("/analyze")
async def analyze_transcript(file: UploadFile = File(...)):
    try:
        print(f"📄 Received file: {file.filename}")
        file_bytes = await file.read()

        # Detect file type (PDF or Image)
        if file.filename.lower().endswith(".pdf"):
            print("Detected PDF file — converting pages to images...")
            text = ""
            images = None
            # 1) Try pdf2image (Poppler)
            try:
                if POPPLER_PATH:
                    images = convert_from_bytes(file_bytes, poppler_path=POPPLER_PATH)
                else:
                    images = convert_from_bytes(file_bytes)
                for img in images:
                    text += pytesseract.image_to_string(img) + "\n"
            except Exception as e_pdf2image:
                print("pdf2image failed or Poppler not found:", e_pdf2image)
                # 2) Try PyMuPDF (no Poppler) — extract text layer first
                if fitz is None:
                    raise RuntimeError("PDF support requires either Poppler (pdf2image) or PyMuPDF. Install with: pip install pymupdf")
                doc = fitz.open(stream=file_bytes, filetype="pdf")
                # Extract embedded text (works for digital PDFs)
                text_parts = []
                for page in doc:
                    t = page.get_text("text")
                    if t:
                        text_parts.append(t)
                text = "\n".join(text_parts).strip()
                # 3) If no text layer (scanned), render pages and OCR
                if not text:
                    print("No embedded text found — rendering pages with PyMuPDF for OCR...")
                    text = ""
                    for page in doc:
                        pix = page.get_pixmap(dpi=300)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        text += pytesseract.image_to_string(img) + "\n"
        else:
            image = Image.open(io.BytesIO(file_bytes))
            text = pytesseract.image_to_string(image)

        print("\n🧾 OCR Extracted Text:\n", text)

        # Enhanced OCR error normalization - fix common OCR mistakes
        text_normalized = text
        # Fix "All" -> "AII" when followed by digits (common OCR error)
        text_normalized = re.sub(r'\bAll(\d{3})\b', r'AII\1', text_normalized, flags=re.IGNORECASE)
        # Fix common character confusions: O->0, I->1, l->1, S->5, Z->2
        # But be careful - only fix in course codes context
        text_normalized = re.sub(r'\b([A-Z]{1,3})0([A-Z])(\d{3})\b', r'\1O\2\3', text_normalized)  # Fix O->0 in codes
        text_normalized = re.sub(r'\b([A-Z])1([A-Z]{1,2})(\d{3})\b', r'\1I\2\3', text_normalized)  # Fix I->1 in codes
        # Fix common misreadings: rn->m, cl->d, vv->w
        text_normalized = re.sub(r'\brn\b', 'm', text_normalized, flags=re.IGNORECASE)
        # Normalize whitespace and special characters
        text_normalized = re.sub(r'\s+', ' ', text_normalized)  # Multiple spaces to single space
        text_normalized = re.sub(r'[^\w\s/\-]', ' ', text_normalized)  # Remove special chars except / and -
        # Fix common transcript formatting issues
        text_normalized = re.sub(r'(\d{3})\s*[/\-]\s*(\d{3})', r'\1/\2', text_normalized)  # Normalize separators
        
        # Helper function to normalize course names for comparison
        def normalize_name(name):
            """Normalize course name for consistent matching"""
            name = name.upper()
            # Remove special characters, extra spaces
            name = re.sub(r'[^\w\s]', '', name)
            name = ' '.join(name.split())
            return name.strip()

        # Alias mapping: canonical name -> list of acceptable variants (all normalized)
        NAME_ALIASES = {
            # Treat these as the same course
            normalize_name("Computer Organization and Architecture"): [
                normalize_name("Computer Organization and Architecture"),
                normalize_name("Computer Architecture"),
            ],
        }

        # Build a reverse lookup: variant -> canonical
        VARIANT_TO_CANONICAL = {}
        for canonical, variants in NAME_ALIASES.items():
            for v in variants:
                VARIANT_TO_CANONICAL[v] = canonical

        def canonicalize_name(name: str) -> str:
            n = normalize_name(name)
            return VARIANT_TO_CANONICAL.get(n, n)

        # General canonicalization for broader equivalence (e.g., Intro vs Introduction, & vs AND, Lab vs Laboratory)
        STOPWORDS = {"AND", "OF", "THE", "TO", "FOR", "IN", "WITH", "ON"}
        TOKEN_MAP = {
            "&": "AND",
            "INTRODUCTION": "INTRO",
            "INTRO": "INTRO",
            "BASICS": "FUNDAMENTALS",
            "FUNDAMENTALS": "FUNDAMENTALS",
            "LABORATORY": "LAB",
            "LAB": "LAB",
            "ENGINEERING": "ENG",
            "AND": "AND",  # preserved to be removed by stopwords
        }

        ROMAN_MAP = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5"}

        def normalize_tokens(text_value: str) -> list:
            t = text_value.upper()
            t = t.replace("&", " AND ")
            t = re.sub(r"[^A-Z0-9\s]", " ", t)
            t = " ".join(t.split())
            tokens = []
            for raw in t.split():
                tok = TOKEN_MAP.get(raw, raw)
                # Normalize standalone roman numerals
                tok = ROMAN_MAP.get(tok, tok)
                if tok in STOPWORDS:
                    continue
                tokens.append(tok)
            return tokens

        def canonical_key(name_value: str) -> str:
            return " ".join(normalize_tokens(name_value))

        def canonical_token_set(name_value: str) -> set:
            return set(normalize_tokens(name_value))
        
        # AI processing (Gemini or OpenAI)
        ai_review = "No AI review available."
        ai_courses = []
        ai_course_names = []
        ai_provider_name = AI_PROVIDER.upper()
        
        # Prepare curriculum context for AI (first 20 courses as examples)
        curriculum_sample = json.dumps([{"code": c["code"], "name": c["name"]} for c in curriculum[:20]], indent=2)
        
        try:
            # Enhanced prompt with curriculum context for better accuracy
            prompt = f"""You are an expert at analyzing academic transcripts. Extract course information from the OCR text below.

CONTEXT - Sample courses from the curriculum (format: CODE - NAME):
{curriculum_sample}

INSTRUCTIONS:
1. Carefully read the OCR text below (it may contain OCR errors like "All" instead of "AII", missing spaces, etc.)
2. Identify ALL course codes and their corresponding course names
3. Correct common OCR errors (e.g., "All430" should be "AII430")
4. Extract course codes in format: LETTERS followed by 3 digits (e.g., AII430, SWE492, ENG201)
5. Match course names even if they have slight variations due to OCR errors

IMPORTANT - Output format (EXACTLY as shown):
COURSE_CODES: CODE1, CODE2, CODE3, ...
COURSE_NAMES: NAME1, NAME2, NAME3, ...

OCR Transcript Text:
{text_normalized}

Now extract the courses in the exact format specified above:"""
            
            if AI_PROVIDER == "openai":
                # Use OpenAI with enhanced system prompt (REST to avoid SDK proxy issues on some hosts)
                import requests
                system_prompt = """You are an expert at analyzing academic transcripts and extracting course information. 
Your task is to:
1. Extract course codes (format: 2-4 uppercase letters followed by 3 digits, e.g., AII430, SWE492)
2. Extract corresponding course names
3. Correct common OCR errors (e.g., "All430" → "AII430")
4. Match course names even with OCR variations
5. ALWAYS respond in this EXACT format:
   COURSE_CODES: CODE1, CODE2, CODE3, ...
   COURSE_NAMES: NAME1, NAME2, NAME3, ...
Be precise and only extract courses that are clearly visible in the transcript."""
                api_key = os.getenv("OPENAI_API_KEY")
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 2000,
                }
                resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
                resp.raise_for_status()
                resp_json = resp.json()
                ai_review = resp_json["choices"][0]["message"]["content"].strip()
                print(f"\n🤖 {ai_provider_name} cleaned summary:\n", ai_review)
            else:
                # Use Gemini (default)
                model = genai.GenerativeModel("gemini-2.5-pro")
                response = model.generate_content(prompt)
                ai_review = response.text.strip()
                print(f"\n🤖 {ai_provider_name} cleaned summary:\n", ai_review)
            
            # Enhanced extraction with multiple pattern matching
            # Try multiple patterns to extract course codes
            ai_courses = []
            # Pattern 1: Standard format COURSE_CODES: ...
            ai_codes_match = re.search(r'COURSE_CODES:\s*([^\n]+?)(?:\n|COURSE_NAMES:|$)', ai_review, re.IGNORECASE | re.DOTALL)
            if ai_codes_match:
                codes_str = ai_codes_match.group(1).strip()
                # Extract codes from the string (handle commas, spaces, newlines)
                codes_found = re.findall(r'\b([A-Z]{2,4}\d{3}(?:/[A-Z]{2,4}\d{3})?)\b', codes_str.upper())
                ai_courses.extend(codes_found)
            
            # Pattern 2: Fallback - extract all course codes from entire response
            if not ai_courses:
                ai_courses = re.findall(r'\b([A-Z]{2,4}\d{3}(?:/[A-Z]{2,4}\d{3})?)\b', ai_review.upper())
            
            # Remove duplicates while preserving order
            seen = set()
            ai_courses = [code for code in ai_courses if code not in seen and not seen.add(code)]
            
            # Enhanced course names extraction
            ai_course_names = []
            # Pattern 1: Standard format COURSE_NAMES: ...
            ai_names_match = re.search(r'COURSE_NAMES:\s*(.+?)(?:\n\n|\n[A-Z_]+:|$)', ai_review, re.IGNORECASE | re.DOTALL)
            if ai_names_match:
                names_str = ai_names_match.group(1).strip()
                # Split by comma, but handle commas in parentheses
                # Also handle newlines and multiple spaces
                names_list = re.split(r',\s*(?![^()]*\))', names_str)
                for name in names_list:
                    # Clean up the name
                    name = re.sub(r'\s+', ' ', name.strip())
                    name = re.sub(r'^\d+\.\s*', '', name)  # Remove numbering
                    name = name.strip().strip('.,;:')
                    if name and len(name) > 3:  # Valid name should be longer than 3 chars
                        ai_course_names.append(name)
            
            # Clean up names - remove empty or very short names
            ai_course_names = [name for name in ai_course_names if name and len(name.strip()) > 3]
            
            if ai_courses:
                print(f"🤖 {ai_provider_name} extracted codes:", ai_courses)
            if ai_course_names:
                print(f"🤖 {ai_provider_name} extracted names:", ai_course_names)
                
        except Exception as e:
            print(f"⚠️ {ai_provider_name} error:", e)
            import traceback
            traceback.print_exc()
            ai_review = f"{ai_provider_name} API unavailable. Used OCR result instead."
        
        # Use AI-extracted data (rename variables for compatibility with existing code)
        gemini_review = ai_review
        gemini_courses = ai_courses
        gemini_course_names = ai_course_names

        # Enhanced course code extraction with better OCR error tolerance
        # Extract codes with multiple patterns to catch OCR errors
        ocr_found_codes = []
        
        # Pattern 1: Standard format (2-4 letters + 3 digits)
        codes_standard = re.findall(r"\b[A-Z]{2,4}\d{3}\b", text_normalized.upper())
        ocr_found_codes.extend(codes_standard)
        
        # Pattern 2: Codes with "/" separator (e.g., YIT101/TUR101)
        codes_slash = re.findall(r"\b[A-Z]{2,4}\d{3}/[A-Z]{2,4}\d{3}\b", text_normalized.upper())
        ocr_found_codes.extend(codes_slash)
        
        # Pattern 3: Handle OCR errors - spaces in codes (e.g., "AII 430" -> "AII430")
        codes_with_spaces = re.findall(r"\b([A-Z]{2,4})\s+(\d{3})\b", text_normalized.upper())
        ocr_found_codes.extend([f"{code}{num}" for code, num in codes_with_spaces])
        
        # Pattern 4: Handle OCR errors - mixed case and character confusion
        # Fix common errors: 0->O, 1->I in letter positions
        for match in re.finditer(r"\b([A-Z0-9]{2,4})(\d{3})\b", text_normalized.upper()):
            code_part = match.group(1)
            num_part = match.group(2)
            # Fix common OCR errors in code part
            code_part = code_part.replace('0', 'O').replace('1', 'I').replace('5', 'S')
            if re.match(r'^[A-Z]{2,4}$', code_part):  # Valid code format
                ocr_found_codes.append(f"{code_part}{num_part}")
        
        # Clean and deduplicate
        ocr_found_codes = list(set([code.strip().upper() for code in ocr_found_codes if code.strip()]))
        
        # Enhanced AI code verification with fuzzy matching
        verified_ai_codes = []
        for ai_code in gemini_courses:
            code_upper = ai_code.upper().strip()
            # Exact match
            if code_upper in text_normalized.upper():
                verified_ai_codes.append(code_upper)
                continue
            
            # Fuzzy match - check for OCR errors
            # Replace common OCR error patterns
            code_variants = [
                code_upper,
                code_upper.replace('II', 'All'),  # AII -> All
                code_upper.replace('I', '1'),     # I -> 1
                code_upper.replace('O', '0'),     # O -> 0
                code_upper.replace('S', '5'),     # S -> 5
            ]
            
            # Check if any variant appears in text
            for variant in code_variants:
                if variant in text_normalized.upper() or re.search(re.escape(variant), text_normalized, re.IGNORECASE):
                    verified_ai_codes.append(code_upper)
                    break
            
            # Also check if code parts appear separately (OCR might split them)
            if len(code_upper) >= 5:
                code_prefix = code_upper[:3]
                code_suffix = code_upper[3:]
                # Check if prefix and suffix appear near each other (within 10 chars)
                prefix_positions = [m.start() for m in re.finditer(re.escape(code_prefix), text_normalized, re.IGNORECASE)]
                suffix_positions = [m.start() for m in re.finditer(re.escape(code_suffix), text_normalized, re.IGNORECASE)]
                
                for p_pos in prefix_positions:
                    for s_pos in suffix_positions:
                        if abs(p_pos - s_pos) <= 10:  # Close together
                            verified_ai_codes.append(code_upper)
                            break
                    if code_upper in verified_ai_codes:
                        break
        
        # Merge OCR and verified AI codes (prioritize OCR, then AI)
        all_codes = list(set(ocr_found_codes + verified_ai_codes))
        found_courses = all_codes
        
        print("✅ Found course codes (OCR):", ocr_found_codes)
        if verified_ai_codes:
            print(f"✅ Verified {ai_provider_name} codes:", verified_ai_codes)
        print("✅ All found codes:", found_courses)

        # Group curriculum by course code and by name
        # Also create a mapping from course object to its index (for accurate tracking)
        curriculum_by_code = defaultdict(list)
        curriculum_by_name = defaultdict(list)  # keyed by canonical name
        course_to_index = {}  # Map course dict to its index in curriculum
        
        for idx, course in enumerate(curriculum):
            code = course["code"].strip().upper()
            name_canonical = canonicalize_name(course["name"])  # use canonical
            curriculum_by_code[code].append((course, idx))  # Store with index
            curriculum_by_name[name_canonical].append((course, idx))  # Store with index
            # Create unique key for course (by reference, but we'll use code+name+idx)
            course_key = (code, name_canonical, idx)
            course_to_index[course_key] = idx

        completed = []
        completed_codes = set()  # Track which codes we've already matched
        completed_names = set()  # Track which names we've already matched
        completed_curriculum_indices = set()  # Track which curriculum entries (by index) are completed
        
        # First pass: Match by course codes
        for code, course_list_with_idx in curriculum_by_code.items():
            matches_in_transcript = found_courses.count(code)

            # Special handling for electives
            if code in ["TE", "FE", "UE"]:  # technical/free/university elective
                if code == "TE":
                    name_match_count = len(re.findall(r"(?i)\btechnical elective\b", text_normalized))
                elif code == "FE":
                    name_match_count = len(re.findall(r"(?i)\bfree elective\b", text_normalized))
                elif code == "UE":
                    name_match_count = len(re.findall(r"(?i)\buniversity elective\b", text_normalized))
                else:
                    name_match_count = 0
                matches_in_transcript = max(matches_in_transcript, name_match_count)

            # Mark detected occurrences as completed
            # For repeated codes (like TE), count all occurrences in transcript
            if matches_in_transcript > 0:
                completed_codes.add(code)
                # Only mark the number of curriculum entries that match occurrences in transcript
                # If transcript has 3 TEs and curriculum has 5 TE entries, only mark 3 as completed
                entries_to_mark = min(matches_in_transcript, len(course_list_with_idx))
                
                # Mark only the matching number of curriculum entries
                for i in range(entries_to_mark):
                    course_obj, curriculum_idx = course_list_with_idx[i]
                    completed_curriculum_indices.add(curriculum_idx)
                
                # Then, add occurrences to completed list (for display - can have duplicates)
                # Count all occurrences, even if more than curriculum entries
                for i in range(matches_in_transcript):
                    # If more occurrences than curriculum entries, use the last entry
                    course_idx = min(i, len(course_list_with_idx) - 1)
                    course_obj, curriculum_idx = course_list_with_idx[course_idx]
                    c = dict(course_obj)
                    c["geminiConfidence"] = "high"
                    c["matchedBy"] = "code"
                    completed.append(c)
                    completed_names.add(normalize_name(c["name"]))
                    # Note: curriculum_idx already added to completed_curriculum_indices above
        
        # Second pass: Match by course names (for courses not already matched by code)
        # Search for course names in the OCR text ONLY (not Gemini review)
        # Gemini review is only used for code/name extraction, not for matching
        text_for_matching = text_normalized
        # Precompute canonical tokens for OCR text to enable broader name equivalence matching
        text_canonical_tokens = set(normalize_tokens(text_for_matching))
        
        for canonical_name, course_list_with_idx in curriculum_by_name.items():
            # Skip if already matched by code
            if canonical_name in completed_names:
                continue
            
            # Enhanced name matching with fuzzy tolerance for OCR errors
            variants = NAME_ALIASES.get(canonical_name, [canonical_name])
            name_found = False
            total_occurrences = 0
            
            # Try exact match first
            for variant in variants:
                # Exact match with flexible spacing
                search_words = variant.split()
                if len(search_words) >= 2:
                    # Build pattern that allows flexible spacing and minor OCR errors
                    pattern_parts = []
                    for word in search_words:
                        # Escape the word for regex, but allow flexible matching
                        # We'll use a simpler approach - just escape and allow flexible spacing
                        pattern_parts.append(re.escape(word))
                    
                    # Allow 1-3 spaces or newlines between words
                    search_pattern = r'\s+'.join(pattern_parts)
                    occurrences = re.findall(rf'\b{search_pattern}\b', text_for_matching, re.IGNORECASE)
                    total_occurrences += len(occurrences)
                    if occurrences:
                        name_found = True
                else:
                    # Single word - simpler match
                    search_pattern = re.escape(variant)
                    occurrences = re.findall(rf'\b{search_pattern}\b', text_for_matching, re.IGNORECASE)
                    total_occurrences += len(occurrences)
                    if occurrences:
                        name_found = True
            
            # Also check if AI extracted this name
            if not name_found and gemini_course_names:
                course_name_normalized = normalize_name(canonical_name)
                for ai_name in gemini_course_names:
                    ai_name_normalized = normalize_name(ai_name)
                    # Check if significant portion of words match
                    course_words = set(course_name_normalized.split())
                    ai_words = set(ai_name_normalized.split())
                    # If 70% of words match, consider it a match
                    if len(course_words) > 0 and len(ai_words) > 0:
                        common_words = course_words.intersection(ai_words)
                        match_ratio = len(common_words) / max(len(course_words), len(ai_words))
                        if match_ratio >= 0.7:  # 70% word match
                            name_found = True
                            total_occurrences += 1
                            break
            
            matched_confidence = "high"  # High confidence for exact name match
            
            if name_found:
                # Count how many times this exact name appears in transcript
                name_occurrences = total_occurrences
                
                # Match courses based on how many times the name appears in transcript
                # If name appears N times, match up to N curriculum entries (one per occurrence)
                entries_to_match = min(name_occurrences, len(course_list_with_idx))
                matched_entries = 0
                
                for course_obj, curriculum_idx in course_list_with_idx:
                    if matched_entries >= entries_to_match:
                        break
                    
                    code = course_obj["code"].strip().upper()
                    # If code already completed, skip (already matched by code)
                    if code in completed_codes:
                        continue
                    
                    # Match this curriculum entry
                    c = dict(course_obj)
                    c["geminiConfidence"] = matched_confidence  # Always "high" for exact match only
                    c["matchedBy"] = "name"
                    completed.append(c)
                    completed_codes.add(code)
                    completed_names.add(canonical_name)
                    # Track curriculum index (use stored index)
                    completed_curriculum_indices.add(curriculum_idx)
                    matched_entries += 1
                    print(f"✅ Matched by name (exact): {c['name']} ({c['code']}) - {matched_confidence} confidence")
                    
                    # If name appears more times than unique codes, add duplicates for display
                    # But only count unique curriculum entries
                    if name_occurrences > matched_entries:
                        # Add display duplicates (same curriculum entry, different display instances)
                        for occ in range(matched_entries, name_occurrences):
                            c_dup = dict(course_obj)  # Same course for display
                            c_dup["geminiConfidence"] = matched_confidence
                            c_dup["matchedBy"] = "name"
                            c_dup["code"] = code
                            completed.append(c_dup)  # Add to display list but don't count again in curriculum_indices
                            print(f"✅ Matched by name (display duplicate {occ+1}): {c_dup['name']} ({c_dup['code']})")
                continue  # skip canonical matching if exact variant matched

            # If exact variant didn't match, try general canonical token match (medium confidence)
            # Require all canonical tokens of the curriculum name to be present in OCR text
            name_tokens = canonical_token_set(canonical_name)
            # Only attempt if at least two meaningful tokens
            if len(name_tokens) >= 2 and name_tokens.issubset(text_canonical_tokens):
                entries_to_match = min(1, len(course_list_with_idx))  # conservative: mark one occurrence
                matched_entries = 0
                for course_obj, curriculum_idx in course_list_with_idx:
                    if matched_entries >= entries_to_match:
                        break
                    code = course_obj["code"].strip().upper()
                    if code in completed_codes:
                        continue
                    c = dict(course_obj)
                    c["geminiConfidence"] = "medium"
                    c["matchedBy"] = "name_canonical"
                    completed.append(c)
                    completed_codes.add(code)
                    completed_names.add(canonical_name)
                    completed_curriculum_indices.add(curriculum_idx)
                    matched_entries += 1
                    print(f"✅ Matched by canonical name tokens: {c['name']} ({c['code']}) - medium confidence")
                        # Don't add more curriculum indices - already counted above
        
        # Third pass: Match remaining courses that weren't matched by code or name
        # ONLY match if the code actually appears in the transcript OCR text (not just Gemini review)
        # This ensures we only count courses from the uploaded image
        all_curriculum_codes = {course["code"].strip().upper() for course in curriculum}
        
        # Check for any codes found in OCR text that we haven't matched yet
        # Only use codes from OCR (found_courses from line 130), not from Gemini only
        ocr_found_codes = re.findall(r"[A-Z]{2,4}\d{3}", text_normalized.upper())
        ocr_found_codes.extend(re.findall(r"\b[A-Z]{2,4}\d{3}/[A-Z]{2,4}\d{3}\b", text_normalized.upper()))
        ocr_found_codes = [code.strip().upper() for code in ocr_found_codes]
        
        for code in set(ocr_found_codes):  # Use set to avoid duplicates
            if code in all_curriculum_codes and code not in completed_codes:
                if code in curriculum_by_code:
                    for course_obj, curriculum_idx in curriculum_by_code[code]:
                        c = dict(course_obj)
                        c["geminiConfidence"] = "low"
                        c["matchedBy"] = "code_ocr_only"
                        completed.append(c)
                        completed_codes.add(code)
                        completed_names.add(normalize_name(c["name"]))
                        # Track curriculum index (use stored index)
                        completed_curriculum_indices.add(curriculum_idx)
                        print(f"✅ Matched by OCR code: {c['code']} ({c['name']})")
                        break
        
        # Build remaining courses list
        # Count remaining based on which curriculum entries are NOT completed
        remaining = []
        for idx, course in enumerate(curriculum):
            # Only add if this specific curriculum entry is not completed
            if idx not in completed_curriculum_indices:
                remaining.append(course)

        # Calculate completion percentage
        # Total courses = all entries in curriculum (including duplicates like multiple TEs)
        total_courses = len(curriculum)
        
        # Count unique completed curriculum entries (not duplicates from transcript)
        unique_completed_count = len(completed_curriculum_indices)
        
        # Verify calculation: total = completed + remaining
        remaining_count_calculated = total_courses - unique_completed_count
        remaining_count_actual = len(remaining)
        
        # If there's a mismatch, use calculated value for accuracy
        if remaining_count_actual != remaining_count_calculated:
            print(f"⚠️ Warning: Remaining count mismatch! Calculated: {remaining_count_calculated}, Actual: {remaining_count_actual}")
            # Rebuild remaining list to match calculation
            remaining = [course for idx, course in enumerate(curriculum) 
                        if idx not in completed_curriculum_indices]
            remaining_count_actual = len(remaining)
        
        # Completion percentage based on unique curriculum entries completed
        completion_percentage = round((unique_completed_count / total_courses) * 100)

        print(f"🎯 Completed (found in transcript): {len(completed)}, Unique Completed: {unique_completed_count}, Remaining: {remaining_count_actual}, Total: {total_courses}")
        print(f"✅ Verification: {unique_completed_count} + {remaining_count_actual} = {unique_completed_count + remaining_count_actual} (should equal {total_courses})")

        # Return JSON result
        result = {
            "total_courses": total_courses,
            "completed_courses": completed,  # All courses found (including duplicates)
            "unique_completed_count": unique_completed_count,  # Unique curriculum entries completed
            "remaining_courses": remaining,
            "remaining_count": len(remaining),  # This should equal total_courses - unique_completed_count
            "completion_percentage": completion_percentage,
            "gemini_review": gemini_review,
            "ai_provider": AI_PROVIDER
        }

        return JSONResponse(content=result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)
