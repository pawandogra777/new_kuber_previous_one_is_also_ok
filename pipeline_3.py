#!/usr/bin/env python
# coding: utf-8

# In[5]:


import mlflow
import logging
import pandas as pd
from PIL import Image
import time
import re
import os
import base64
import requests
from pdf2image import convert_from_path
from io import BytesIO
#######for kubernetes
import os
########1
os.makedirs("/app/OP", exist_ok=True)
##################
logging.basicConfig(
    filename="eob_pipeline9.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a"   # append mode
)
logging.info("Pipeline started")
# ------------------ VLLM CONFIG ---------------------
vllm_url = "http://host.minikube.internal:8000/v1/chat/completions" # for kubernetes
# vllm_url = "http://172.17.0.1:8000/v1/chat/completions" # for docker
# vllm_url = "http://localhost:8000/v1/chat/completions"
model_name = "Qwen/Qwen3-VL-8B-Instruct-FP8"
MODEL_VERSION = "Qwen3-VL-8B-FP8-v1"
# ----------------------------------------------------

############2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

input_folder = "/lambda/nfs/NDS1/EOB/EOB_1/IP"
###3
os.makedirs(input_folder, exist_ok=True)

# input_folder = os.path.join(BASE_DIR, "IP")
# output_folder = os.path.join(BASE_DIR, "OP")
#######for kuberntes
output_folder = "/lambda/nfs/NDS1/EOB/EOB_1/OP"
####4
os.makedirs(output_folder, exist_ok=True)


# payer_list_path = os.path.join(BASE_DIR, "payer_list.txt")

######5
field_excel_path = os.path.join(BASE_DIR, "field_excel_88.xlsx")



# payer_header_excel = os.path.join(BASE_DIR, "payer_headers.xlsx")
# payer_json_path = os.path.join(BASE_DIR, "payer_databse.json")


# input_folder = r"/lambda/nfs/NDS1/EOB/EOB_1/IP"
# output_folder = r"/lambda/nfs/NDS1/EOB/EOB_1/OP"
os.makedirs(output_folder, exist_ok=True)
# payer_list_path = r"/lambda/nfs/NDS1/EOB/EOB_1/payer_list.txt"
# with open(payer_list_path, "r") as f:
#     KNOWN_PAYERS = [line.strip().upper() for line in f if line.strip()]


# ------------------ EXCEL FIELD CONFIG ---------------------
# field_excel_path = r"/lambda/nfs/NDS1/EOB/EOB_1/field_excel_88.xlsx"
# field_column_name = "FIELD_NAME"


# ------------------ USER PATHS ---------------------
# input_folder = r"/lambda/nfs/NDS1/EOB/EOB_1/IP"
# output_folder = r"/lambda/nfs/NDS1/EOB/EOB_1/OP"
# os.makedirs(output_folder, exist_ok=True)

# # ------------------ EXCEL FIELD CONFIG ---------------------
# field_excel_path = r"/lambda/nfs/NDS1/EOB/EOB_1/field_excel_88.xlsx"
field_column_name = "FIELD_NAME"

field_df = pd.read_excel(field_excel_path)
PAGE_LEVEL_FIELDS = (
    field_df[field_column_name]
    .dropna()
    .astype(str)
    .str.strip()
    .tolist()
)
PAGE_LEVEL_FIELDS_STR = ", ".join(PAGE_LEVEL_FIELDS)
# -----------------------------------------------------------

def is_separator_row(r):
    return all((cell.strip().replace("-", "") == "") for cell in r)

def extract_table_from_text(text):
    if not text or not text.strip():
        return pd.DataFrame()
    # print("text",text)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    rows = []

    for ln in lines:
        if "|" in ln:
            parts = [x.strip() for x in ln.split("|")]
        elif "," in ln:
            parts = [x.strip() for x in ln.split(",")]
        else:
            parts = re.split(r"\s{2,}", ln)

        if len(parts) > 1:
            rows.append(parts)

    if not rows:
        return pd.DataFrame()

    rows = [r for r in rows if not is_separator_row(r)]
    # print("rows",rows)
    if not rows or len(rows[0]) == 0:
        return pd.DataFrame()

    header = rows[0]
    max_len = len(header)

    df_rows = []
    for r in rows[1:]:
        if len(r) < max_len:
            r += [""] * (max_len - len(r))
        elif len(r) > max_len:
            r = r[:max_len]
        df_rows.append(r)

    return pd.DataFrame(df_rows, columns=header)


def call_vllm(page, prompt):
    img_bytes = page.convert("RGB")
    buf = BytesIO()
    img_bytes.save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt}
            ]
        }],
        "temperature": 0,
        "max_tokens": 5000
    }

    r = requests.post(vllm_url, json=payload)
    if r.status_code != 200:
        return ""
    return r.json()["choices"][0]["message"]["content"]

def merge_page_fields(df_table, df_page):
    if df_page.empty:
        return df_table

    for col in df_page.columns:
        if col not in df_table.columns:
            df_table[col] = df_page[col].iloc[0]

    return df_table


# ================== NEW: CHECK-ONLY PROMPT ==================
CHECK_ONLY_PROMPT = """
You are extracting CHECK payment details from an insurance EOB.

TASK:
Extract ONLY the following fields IF AND ONLY IF they appear TOGETHER
in the SAME CHECK payment section on the page:
- Check Date
- Check Number
- Check Amount
- MICR
PRIMARY RULE:
- If an explicit Check Number is printed, extract it.

FALLBACK RULE (STRICT):
- If Check Number is NOT explicitly printed:
  • Look for a MICR line associated with the CHECK.
  • Extract ONLY the FIRST 7 DIGITS from the MICR line.
  • Use those 7 digits as the Check Number.
- If MICR line is NOT present or does not contain at least 7 digits,
  output "" for Check Number.

MICR IDENTIFICATION RULE (MANDATORY):

- A MICR line is ALWAYS the bottom-most printed line on the check.
- It contains ONLY digits and special MICR symbols.
- It is visually separated from other text and often printed in magnetic ink style.
- Ignore any surrounding background noise or dot patterns.
- Extract digits ONLY from the MICR line.
- Do NOT extract numbers from signatures, draft numbers, or headers.

STRICT RULES:
1. Extract values ONLY if Check Date, Check Number (or MICR fallback),
   and Check Amount ALL belong to the SAME CHECK section.
2. If ANY one of the three fields is missing or belongs to a different section,
   output "" for ALL three fields.
3. Do NOT extract EFT / ACH values.
4. Do NOT guess, infer, calculate, or combine values.
5. Copy values EXACTLY as written on the page.
6. Check Date must be in MM/DD/YYYY or YYYY-MM-DD format.
7. Check Number must be numeric only.
8. Check Amount must be numeric only.
9. MICR fallback is allowed ONLY when explicit Check Number is absent.

OUTPUT FORMAT (MANDATORY — EXACT):

- Output MUST be valid CSV.
- Header MUST be EXACTLY:
  Check Date,Check Number,Check Amount,MICR
- Output MUST contain EXACTLY:
  • ONE header row
  • ONE value row

EXAMPLE OUTPUT (CHECK NUMBER FOUND):
Check Date,Check Number,Check Amount,MICR
04/26/2024,5070817,42.24, 5070817

EXAMPLE OUTPUT (MICR FALLBACK USED):
Check Date,Check Number,Check Amount
04/26/2024,1234567,42.24

EXAMPLE OUTPUT (CHECK SECTION NOT FOUND):
Check Date,Check Number,Check Amount,MICR
"","",""

Return ONLY the CSV.
No explanations.
No extra text.
"""

# ================== 4th VLLM CALL: CLAIM-BASED DETAILS ==================
CLAIM_BASED_PROMPT = """
You are extracting CLAIM-LEVEL information from an insurance Explanation of Benefits (EOB) page.

PRIMARY ANCHOR (MANDATORY):
- Claim Number is the ONLY anchor.
- Detect every Claim Number present on the page.
- Treat each Claim Number as the center of a single claim block.
- The Claim Number MUST be extracted ONLY from the column labeled:
  "Claim #", "Payer Claim Ctrl #", "Claim #/Claim Type", "ICN" or equivalent.
CLAIM BLOCK DEFINITION:
- A claim block includes text that appears:
  • On the same line as the Claim Number
  • Immediately above or below it
  • In the same table header or grouped section
  • In nearby labeled fields clearly associated with that Claim Number
- Ignore any information that belongs to other claim numbers or unrelated sections.

SERVICE LINE EXCLUSION (VERY IMPORTANT):
- IGNORE all service-line or line-item data, including:
  • Procedure / Revenue codes
  • Units
  • Charges
  • Allowed / Paid amounts
  • Line-level dates
- Extract ONLY claim-level metadata.
TABLE EXTRACTION BAN (CRITICAL):

- DO NOT extract ANY tables.
- DO NOT extract ANY tabular data, even if it appears to be a claim summary.
- DO NOT extract rows or columns of financial amounts.
- Claim-level extraction must be FIELD-BASED ONLY (label : value).
- If information is presented in a table format, IGNORE IT COMPLETELY.

GENERAL EXTRACTION RULES:
- Extract ALL labeled fields associated with each Claim Number.
- Do NOT assume a fixed schema.
- Do NOT guess or infer missing values.
- If a field is not clearly associated with a Claim Number, ignore it.
- Copy text EXACTLY as it appears.
- Single-line values only.

NAME vs ID SEPARATION (MANDATORY):
- Any value representing a person or entity name must contain ONLY name text.
- Any numeric or alphanumeric identifier must be placed ONLY in ID-type fields.
- If a single line contains both a name and an ID:
  • Split them correctly
  • Do NOT repeat IDs inside name fields.

MULTIPLE CLAIM HANDLING:
- Process each Claim Number independently.
- Do NOT mix values across different claims.

OUTPUT GENERATION (MANDATORY):
- Output must be PIPE-separated.
- FIRST row MUST be a dynamically generated header.
- Header column names MUST be derived from the extracted fields themselves
  (for example: Claim Number, Provider Name, Patient Name, Group ID, Check Number, etc.).
- SECOND row onward MUST contain the extracted values for each Claim Number,
  in the exact same column order as the header.
- If a value does not exist for a column in a given claim, output "".
- All rows MUST have the same number of columns.

HEADER GENERATION RULE (CRITICAL — NON-NEGOTIABLE):

- The header row MUST be generated EXACTLY ONCE.
- The header row MUST appear ONLY as the FIRST row of the output.
- The header row MUST NOT be repeated for each Claim Number.
- Multiple Claim Numbers MUST produce multiple DATA rows under ONE shared header.
- Under NO circumstance should header fields be duplicated or concatenated.
- If more than one Claim Number is extracted, ALL claims MUST align under the SAME single header.

STRICT RULES:
1. Claim Number MUST be present; otherwise do not output any rows.
2. Header MUST appear exactly once (first row only).
3. Do NOT include explanations, labels, or commentary.
4. Return ONLY the pipe-separated output.

"""
# ======================================================================

# ---------------------- PROCESS FILES ----------------------
files = [
    f for f in os.listdir(input_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif', '.pdf'))
]

# files = files[40:]
total_files = len(files)

print(f"\nFound {total_files} files\n")
# print(f"\nFound {len(files)} files\n")
mlflow.set_experiment("EOB_Extraction_Pipeline")
if mlflow.active_run():
    mlflow.end_run()
total_empty_table_pages = 0
total_payer_match_failed = 0
total_files_processed = 0
pipeline_start_time = time.time()

for idx, file in enumerate(files, start=1):
    print(f"\nProcessing file {idx}/{total_files}: {file}")
    with mlflow.start_run():
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("llm_model_version", MODEL_VERSION)
        mlflow.log_param("vllm_url", vllm_url)
        mlflow.log_param("total_input_files", len(files))

        file_start_time = time.time()
        mlflow.log_param("current_file", file)
        logging.info(f"Processing file: {file}")
        logging.info(f"Processing file: {file}")
        logging.info(f"Model Name: {model_name}")
        logging.info(f"Model Version: {MODEL_VERSION}")
        print(f"Start time for file {file}: {time.strftime('%H:%M:%S')}")

        file_path = os.path.join(input_folder, file)

        try:
            pages = []

            if file.lower().endswith(".pdf"):
                pages = convert_from_path(file_path, dpi=300)
            else:
                img = Image.open(file_path)
                if hasattr(img, "n_frames") and img.n_frames > 1:
                    for i in range(img.n_frames):
                        img.seek(i)
                        pages.append(img.copy())
                else:
                    pages = [img]

            print("Total pages detected:", len(pages))
            # pages=pages[3:6]
        except Exception as e:
            print("Open error:", e)
            continue


        # ============== NEW: 3rd VLLM CALL (FIRST PAGE ONLY) ==============
        df_check = pd.DataFrame(columns=["Check Date", "Check Number", "Check Amount"])

        if pages:
            print("Extracting CHECK details from FIRST PAGE only")
            check_text = call_vllm(pages[0], CHECK_ONLY_PROMPT)
            print("check_text",check_text)
            df_tmp = extract_table_from_text(check_text)
            # print("df_tmp",df_tmp)
            if not df_tmp.empty:
                df_check = df_tmp.iloc[:1]
        # =================================================================

        all_pages = []
        claim_pages = []
        best_payer = ""
        best_payee = ""

        for i, page in enumerate(pages):
            print(f"Page {i + 1}")
                    # ---------------- PAGE FIELD PROMPT ----------------
            PAGE_PROMPT = f"""

            You are extracting FIXED, PAGE-LEVEL fields from page.

            IMPORTANT CONTEXT (MANDATORY):
            - Extract data from EACH PAGE independently.

            The page contains these extractable fields IN THIS EXACT ORDER:
            1. Payer Name
            2. Payee Name

            TASK:
            Extract EXACTLY the following fields:
            {PAGE_LEVEL_FIELDS_STR}

            FIELD DEFINITIONS (STRICT — DO NOT MIX VALUES):

            Payer Name:
            - MUST be an INSURANCE COMPANY.
            - MUST include the COMPLETE postal address immediately associated with the payer.
            - Address MUST include ALL of the following TOGETHER:
              • Street or PO Box
              • City
              • State
              • ZIP code
            - Combine payer name and full address into ONE continuous value.
            - DO NOT extract payee, hospital, provider, or patient information here.

            Payee Name:
            - MUST be a HOSPITAL, CLINIC, MEDICAL GROUP, PROVIDER, OR EMS / AMBULANCE / Rescue / RESCUE SERVICE.
            - MUST include the COMPLETE postal address immediately associated with the provider.
            - Address MUST include ALL of the following TOGETHER:
              • Street or PO Box
              • City
              • State
              • ZIP code
            - Combine provider name and full address into ONE continuous value.
            - DO NOT extract insurance or payer information here.
            - Payee MAY be an individual or provider receiving payment.


            ABSOLUTE ADDRESS REQUIREMENT (HARD STOP RULE):
            - Extract Payer Name or Payee Name ONLY IF the COMPLETE postal address is present.
            - COMPLETE address means Street/PO Box + City + State + ZIP present TOGETHER.
            - If ANY component is missing:
              • DO NOT extract that field
              • Output "" for that field
            - DO NOT extract partial addresses.
            - DO NOT extract name-only entries.
            - DO NOT combine text from different page locations.
            - Name and address MUST be visually and textually contiguous.

            LOGO–ADDRESS ASSOCIATION RULE (MANDATORY):
            - The Payer name MAY appear as a LOGO or standalone word (e.g., "DMBA").
            - If a LOGO or short name appears near the top of the page:
              • It may be associated with the nearest complete postal address
              • ONLY if that address clearly belongs to the same entity
            - The logo name and address do NOT need to be on the same line.
            - DO NOT associate a logo with a BANK address.
            - DO NOT associate across different page sections.


            BANK ROLE DISAMBIGUATION (CRITICAL):
            - A BANK may appear on the page ONLY as the ISSUING or PROCESSING institution.
            - The ISSUING BANK is NOT the Payer and NOT the Payee.
            - If multiple organizations appear:
              • Identify the entity RESPONSIBLE FOR PAYMENT as the Payer.
              • Ignore the bank even if it has a full address.
            - NEVER extract an issuing bank as Payer or Payee.

            BANK AND NUMBER EXCLUSION RULE (MANDATORY):
            - BANKS or FINANCIAL INSTITUTIONS are NEVER Payer or Payee.
            - Exclude values containing:
              Bank, Banc, Banking, Financial, Credit Union, Trust
            - If a candidate value STARTS WITH a number:
              • Treat it as NOT FOUND
              • Output ""
            ENTITY PRIORITY RULE (MANDATORY):
            - Prefer NON-BANK entities when selecting Payer or Payee.
            - If a BANK and a NON-BANK entity both have complete postal addresses:
              → ALWAYS select the NON-BANK entity.
            - Issuing or processing banks MUST be ignored even if a full address is present.

            ABSOLUTE BANK ADDRESS EXCLUSION (HARD STOP):
            - ANY address associated with a BANK or FINANCIAL INSTITUTION is INVALID.
            - This includes lockbox addresses, payment remittance addresses, or mailing addresses.
            - If the name OR address contains bank-related terms such as:
              Bank, N.A., N.A., N A, Chase, JPMorgan, Wells Fargo, Citi, Citibank, PNC, BOA, BofA
              → DO NOT extract.
            - Even if a FULL address appears, treat it as NOT FOUND.
            - Output "" for that field.

            STRICT RULES (NON-NEGOTIABLE):
            1. Extract ONLY the fields listed above.
            2. Each field MUST have EXACTLY ONE value.
            3. Full address is REQUIRED for extraction.
            4. NEVER mix payer and provider information.
            5. NEVER guess, infer, or assume.
            6. Copy text EXACTLY as written.
            7. Preserve original line order.
            8. If a field is NOT FOUND of the page, output "".

            FLATTEN MULTI-LINE TEXT (MANDATORY):
            - For each field, merge all lines into ONE single line.
            - Use exactly ONE space between lines.
            - Do NOT include any line breaks.
            - The final output MUST be a single continuous line per field.


            CRITICAL PIPE NORMALIZATION RULE (MANDATORY):
            - Output MUST contain EXACTLY 2 fields.
            - MUST NOT start or end with |.
            - Missing fields MUST be explicitly written as "".
            - Output EACH field as ONE SINGLE CONTINUOUS LINE.
            - Correct example:
              ""|Behavioral Health of North Texas LLP PO BOX 639746 CINCINNATI OH 45263-9746
              Aetna Better Health of Texas P.O. Box 982979 El Paso, TX 79998-2979|""
              Aetna Better Health of Texas P.O. Box 982979 El Paso, TX 79998-2979|Behavioral Health of North Texas LLP PO BOX 639746 CINCINNATI OH 45263-9746
            - Incorrect:
              |Aetna Better Health|
              ||Aetna Better Health

            LINE NORMALIZATION RULE:
            - Each field MUST be a SINGLE LINE.
            - Merge multi-line text using ONE space.
            - DO NOT insert line breaks.

            OUTPUT FORMAT (MANDATORY):
            - PIPE-separated output.
            - FIRST row: header.
            - SECOND row: values.
            - EXACTLY one header and one value row.
            - NO explanations, NO extra text.

            OUTPUT FORMAT EXAMPLE:
            Payer Name|Payee Name
            Aetna Better Health of Texas P.O. Box 982979 El Paso, TX 79998-2979|Behavioral Health of North Texas LLP PO BOX 639746 CINCINNATI OH 45263-9746
            """
            if i < 3:
                # print("i =", i)
                w, h = page.size

                if i == 0:
                    # print("ooo (FULL PAGE)")
                    image_for_llm = page
                else:
                    # print("llll (TOP 50%)")
                    image_for_llm = page.crop((0, 0, w, int(h * 0.50)))

                page_text = call_vllm(image_for_llm, PAGE_PROMPT)
                print("page_text:", page_text)

                df_page = extract_table_from_text(page_text)
            else:
                df_page = pd.DataFrame()        
            if not df_page.empty:
                payer = df_page.get("Payer Name", [""])[0].strip()
                payee = df_page.get("Payee Name", [""])[0].strip()

                if len(payer) > len(best_payer):
                    best_payer = payer

                if len(payee) > len(best_payee):
                    best_payee = payee

            # ---------------- TABLE PROMPT ----------------
            TABLE_PROMPT = f"""


            You are given an image of a document that contains one or more service line sections with headers and without headers.

            TASK:
            Extract service-line data visible in the image with headers and without headers.

            DEFINITION:
            Service-line data refers to rows that represent individual billed services, including dates, procedure/service codes, units, charges, allowed amounts, adjustments, explanations, and payments.

            RULES:

            - The page may contain MULTIPLE independent service-line sections. Each sections MUST be extracted separately using the same rules.



            Do NOT infer, normalize, rename, or calculate values.
            Ignore free text unless it is part of a valid service-line row.

            OUTPUT FORMAT:
            - Pipe-separated format ONLY: `col1 | col2 | col3 | ...`|coln




            """

            table_text = call_vllm(page, TABLE_PROMPT)
            print('table_text',table_text)
            df_table = extract_table_from_text(table_text)

            if df_table.empty:
                mlflow.log_metric("empty_table_pages", 1)
                total_empty_table_pages += 1   # ✅ ADD THIS
                logging.warning(f"Empty table on page {i+1}")
                continue

            # ============== 4th VLLM CALL (CLAIM-BASED PER PAGE) ==============
            claim_text = call_vllm(page, CLAIM_BASED_PROMPT)
            # print("claim_text", claim_text)

            df_claim = extract_table_from_text(claim_text)
            if not df_claim.empty:
                # keep first occurrence of duplicate column names
                df_claim = df_claim.loc[:, ~df_claim.columns.duplicated()]
                #Remove columns where all rows are empty
                df_claim = df_claim.loc[:, df_claim.apply(lambda col: col.str.strip().any())]

            # REMOVE REPEATED HEADER ROWS
            if not df_claim.empty and "Claim Number" in df_claim.columns:
                df_claim = df_claim[df_claim["Claim Number"] != "Claim Number"]


            if df_claim.empty:
                df_claim = pd.DataFrame([{
                    "Claim Number": "",
                    "Patient Name": "",
                    "Patient Account Number": "",
                    "Patient ID": "",
                    "Member/Subscriber/Insured Name": "",
                    "Member/Subscriber/Insured ID": ""
                }])
            # =================================================================


            df_final = merge_page_fields(df_table, df_page)

            # ========== NEW: MERGE CHECK VALUES INTO EVERY ROW ==========
            if not df_check.empty:
                for col in df_check.columns:
                    df_final[col] = df_check[col].iloc[0]
            else:
                df_final["Check Date"] = ""
                df_final["Check Number"] = ""
                df_final["Check Amount"] = ""
            # ============================================================

            df_final["PAGE_NO"] = i + 1
            all_pages.append((i + 1, df_final))
            # ================= FINAL OVERRIDE: USE BEST PAYER / PAYEE =================
            if best_payer or best_payee:
                updated_pages = []
                for pno, df in all_pages:
                    if best_payer:
                        df["Payer Name"] = best_payer
                    if best_payee:
                        df["Payee Name"] = best_payee
                    updated_pages.append((pno, df))
                all_pages = updated_pages
    # ========================================================================

            claim_pages.append((i + 1, df_claim))
        if all_pages and claim_pages:
            # ================== SAVE FINAL EXCEL ==================
            out_path = os.path.join(output_folder, f"{os.path.splitext(file)[0]}_FINAL.xlsx")
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                for pno, df in all_pages:
                    df.to_excel(writer, sheet_name=f"PAGE_{pno}", index=False)
            print("Saved:", out_path)

            # ================== SAVE CLAIM-BASED EXCEL ==================
            claim_out_path = os.path.join(output_folder, f"{os.path.splitext(file)[0]}_CLAIM_BASED.xlsx")
            with pd.ExcelWriter(claim_out_path, engine="openpyxl") as writer:
                for pno, dfc in claim_pages:
                    dfc.to_excel(writer, sheet_name=f"PAGE_{pno}", index=False)
            print("Saved:", claim_out_path)
            file_end_time = time.time()
            total_seconds = file_end_time - file_start_time

            minutes = int(total_seconds // 60)
            seconds = round(total_seconds % 60, 2)
            mlflow.log_metric("processing_time_seconds", total_seconds)
            mlflow.log_metric("pages_in_file", len(pages))
            logging.info(f"Completed file: {file} in {total_seconds} sec")
            total_files_processed += 1

            print(
                f" File completed: {file} | "
                f"Total Time Taken: {minutes} min {seconds} sec"
            )
pipeline_end_time = time.time()
total_pipeline_time = pipeline_end_time - pipeline_start_time

mlflow.log_metric("total_files_processed", total_files_processed)
mlflow.log_metric("total_empty_table_pages", total_empty_table_pages)
mlflow.log_metric("total_payer_match_failed", total_payer_match_failed)
mlflow.log_metric("total_pipeline_time_seconds", total_pipeline_time)

logging.info(f"PIPELINE SUMMARY | Files={total_files_processed} | EmptyTables={total_empty_table_pages} | PayerFails={total_payer_match_failed} | TotalTime={total_pipeline_time}")






# In[ ]:




