"""
Google Form Auto-Filler
========================
Fills the Student Satisfaction Survey form with data from extended_google_form_responses.csv
Form URL: https://forms.gle/g3qtP9p5C4G2VGUV7

Requirements:
    pip install selenium pandas webdriver-manager

Usage:
    python fill_google_form.py

    # Fill only specific rows (0-indexed, excluding header):
    python fill_google_form.py --start 0 --end 10

    # Run without browser window (headless):
    python fill_google_form.py --headless
"""

import time
import argparse
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager

# ─── CONFIG ──────────────────────────────────────────────────────────────────

FORM_URL = "https://docs.google.com/forms/d/e/1FAIpQLSdWHJcDDvaf7A2zRhn_QcNloNsHBsTQFYsNcrQ0z1apYb5h_g/viewform"
CSV_PATH = "extended_google_form_responses.csv"   # <-- update path if needed
WAIT_TIMEOUT = 15       # seconds to wait for elements
DELAY_BETWEEN_ROWS = 2  # seconds between submissions (be polite to Google)

# ─── COLUMN → FORM QUESTION MAPPING ──────────────────────────────────────────
# The form has multiple pages. Page 1 has demographic questions.
# Pages 2-7 each hold one section of Likert-scale statements.
# The last page has the open-ended text questions.

# Likert scale answer values used in the CSV
LIKERT_SCALE = [
    "Strongly Disagree",
    "Disagree",
    "Neutral",
    "Agree",
    "Strongly Agree",
]

# Satisfaction scale (same labels, different section header in form)
SATISFACTION_SCALE = LIKERT_SCALE  # reuses same labels

# CSV columns, in order they appear in the CSV (after Timestamp)
COL_GENDER        = "Gender"
COL_AGE           = "Age Group"
COL_STUDY_LEVEL   = "What is your current level of study?"
COL_ATTENDANCE    = "  How often do you attend online classes?  "
COL_DEVICE        = "  What device do you mainly use for online learning?  "

# Teacher–Student Interaction (5 items)
TSI_COLS = [
    "Please rate your agreement with the following statements regarding Teacher–Student Interaction: [My instructor responds to my questions promptly.]",
    "Please rate your agreement with the following statements regarding Teacher–Student Interaction: [My instructor provides clear explanations during online classes.]",
    "Please rate your agreement with the following statements regarding Teacher–Student Interaction: [I receive helpful feedback from my instructor on assignments.]",
    "Please rate your agreement with the following statements regarding Teacher–Student Interaction: [Communication with my instructor is easy in online classes.]",
    "Please rate your agreement with the following statements regarding Teacher–Student Interaction: [Instructor support improves my learning experience in online classes.]",
]

# Technical Issues (5 items)
TECH_COLS = [
    "Please rate your agreement with the following statements regarding Technical Issues: [I experience internet connectivity problems during online classes.]",
    "Please rate your agreement with the following statements regarding Technical Issues: [The online learning platform is easy to use.]",
    "Please rate your agreement with the following statements regarding Technical Issues: [Technical problems affect my ability to participate in online classes.]",
    "Please rate your agreement with the following statements regarding Technical Issues: [I receive adequate technical support when I face technical issues.]",
    "Please rate your agreement with the following statements regarding Technical Issues: [Technical issues reduce my satisfaction with online learning.]",
]

# Course Content & Instructional Design (5 items)
CONTENT_COLS = [
    "Please rate your agreement with the following statements regarding Course Content & Instructional Design: [Course materials provided online are well organized.]",
    "Please rate your agreement with the following statements regarding Course Content & Instructional Design: [The learning objectives of online courses are clearly explained.]",
    "Please rate your agreement with the following statements regarding Course Content & Instructional Design: [Online course content helps me understand the subject effectively.]",
    "Please rate your agreement with the following statements regarding Course Content & Instructional Design: [The assignments and activities support my learning.]",
    "Please rate your agreement with the following statements regarding Course Content & Instructional Design: [The course structure makes online learning easy to follow.]",
]

# Flexibility of Online Learning (5 items)
FLEX_COLS = [
    "Please rate your agreement with the following statements regarding Flexibility of Online Learning: [Online learning allows me to study at convenient times.]",
    "Please rate your agreement with the following statements regarding Flexibility of Online Learning: [I can easily access course materials anytime.]",
    "Please rate your agreement with the following statements regarding Flexibility of Online Learning: [Online learning helps me manage my time effectively.]",
    "Please rate your agreement with the following statements regarding Flexibility of Online Learning: [Flexibility in online learning improves my learning experience.]",
    "Please rate your agreement with the following statements regarding Flexibility of Online Learning: [I prefer online learning because of its flexibility.]",
]

# Student Engagement (5 items)
ENGAGE_COLS = [
    "Please rate your agreement with the following statements regarding Student Engagement: [I actively participate in online class discussions.]",
    "Please rate your agreement with the following statements regarding Student Engagement: [Online classes encourage interaction with other students.]",
    "Please rate your agreement with the following statements regarding Student Engagement: [Group activities or discussions improve my learning experience.]",
    "Please rate your agreement with the following statements regarding Student Engagement: [I feel engaged during online learning sessions.]",
    "Please rate your agreement with the following statements regarding Student Engagement: [Online learning motivates me to participate in course activities.]",
]

# Student Satisfaction (5 items)
SATIS_COLS = [
    "How would you rate the effectiveness of the following elements of Student Satisfaction? [Overall, I am satisfied with online learning.]",
    "How would you rate the effectiveness of the following elements of Student Satisfaction? [Online learning meets my learning expectations.]",
    "How would you rate the effectiveness of the following elements of Student Satisfaction? [I would recommend online learning to other students.]",
    "How would you rate the effectiveness of the following elements of Student Satisfaction? [I would like to continue using online learning in the future.]",
    "How would you rate the effectiveness of the following elements of Student Satisfaction? [Online learning is effective for my education.]",
]

COL_TOOLS      = "Please select the online tools or platforms that you found most effective for your learning:"
COL_CHALLENGE  = "What is the single biggest challenge you face/faced while participating in online learning?"
COL_CHANGE     = "If you could change one thing about your current online learning environment, what would it be?"

# ─── HELPERS ─────────────────────────────────────────────────────────────────

def make_driver(headless: bool) -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1200,900")
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=options)


def wait_for(driver, locator, timeout=WAIT_TIMEOUT):
    return WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located(locator)
    )


def click_radio_or_checkbox(driver, label_text: str):
    """
    Clicks the radio button / checkbox whose visible label matches label_text.
    Google Forms wraps labels in <span> inside <label> elements.
    """
    # Try exact match first, then partial
    xpaths = [
        f"//span[normalize-space(text())='{label_text}']",
        f"//div[@role='radio']//span[contains(text(),'{label_text}')]",
        f"//div[@role='checkbox']//span[contains(text(),'{label_text}')]",
        f"//label[.//span[normalize-space(text())='{label_text}']]",
    ]
    for xpath in xpaths:
        try:
            el = driver.find_element(By.XPATH, xpath)
            driver.execute_script("arguments[0].scrollIntoView(true);", el)
            el.click()
            return True
        except NoSuchElementException:
            continue
    print(f"    ⚠  Could not find option: '{label_text}'")
    return False


def click_radio_in_matrix(driver, row_text: str, col_value: str):
    """
    For Likert matrix questions: find the row by its label text, then click
    the radio in that row that corresponds to col_value.
    Google Forms renders these as role=radiogroup per row.
    """
    # Find the row container
    row_xpaths = [
        f"//div[@role='radiogroup'][.//span[normalize-space(text())='{row_text}']]",
        f"//div[contains(@class,'freebirdFormviewerViewItemsGridRow')][.//span[contains(text(),'{row_text[:40]}')]]",
    ]
    row_el = None
    for xpath in row_xpaths:
        try:
            row_el = driver.find_element(By.XPATH, xpath)
            break
        except NoSuchElementException:
            continue

    if row_el is None:
        # Fallback: iterate all radiogroups and find matching label
        groups = driver.find_elements(By.XPATH, "//div[@role='radiogroup']")
        for g in groups:
            if row_text[:30].strip() in g.text:
                row_el = g
                break

    if row_el is None:
        print(f"    ⚠  Could not find row: '{row_text[:50]}...'")
        return False

    # Within the row, find radio with aria-label or data-value matching col_value
    radios = row_el.find_elements(By.XPATH, ".//div[@role='radio']")
    for r in radios:
        aria = r.get_attribute("aria-label") or ""
        data = r.get_attribute("data-value") or ""
        if col_value in aria or col_value == data:
            driver.execute_script("arguments[0].scrollIntoView(true);", r)
            r.click()
            return True

    # Fallback: match by position using LIKERT_SCALE index
    if col_value in LIKERT_SCALE:
        idx = LIKERT_SCALE.index(col_value)
        if idx < len(radios):
            driver.execute_script("arguments[0].scrollIntoView(true);", radios[idx])
            radios[idx].click()
            return True

    print(f"    ⚠  Could not find '{col_value}' in row '{row_text[:40]}...'")
    return False


def fill_text(driver, placeholder_or_label: str, value: str):
    """Fill a short-answer or paragraph text box."""
    if not value or str(value).strip().lower() in ("nan", ""):
        return
    xpaths = [
        f"//textarea[contains(@aria-label,'{placeholder_or_label[:40]}')]",
        f"//input[@type='text'][contains(@aria-label,'{placeholder_or_label[:40]}')]",
        "//textarea",
        "//input[@type='text']",
    ]
    for xpath in xpaths:
        try:
            el = driver.find_element(By.XPATH, xpath)
            el.clear()
            el.send_keys(str(value))
            return True
        except NoSuchElementException:
            continue
    print(f"    ⚠  Could not find text field for: '{placeholder_or_label[:40]}'")
    return False


def click_next(driver):
    """Click the Next button to advance to the next form page."""
    next_btn_xpaths = [
        "//span[text()='Next']/..",
        "//div[@role='button']//span[text()='Next']",
        "//div[contains(@class,'appsMaterialWizButtonPaperbuttonLabel') and text()='Next']/..",
    ]
    for xpath in next_btn_xpaths:
        try:
            btn = driver.find_element(By.XPATH, xpath)
            driver.execute_script("arguments[0].click();", btn)
            time.sleep(1)
            return True
        except NoSuchElementException:
            continue
    print("    ⚠  Next button not found")
    return False


def click_submit(driver):
    """Click the Submit button on the final page."""
    submit_xpaths = [
        "//span[text()='Submit']/..",
        "//div[@role='button']//span[text()='Submit']",
    ]
    for xpath in submit_xpaths:
        try:
            btn = driver.find_element(By.XPATH, xpath)
            driver.execute_script("arguments[0].click();", btn)
            time.sleep(2)
            return True
        except NoSuchElementException:
            continue
    print("    ⚠  Submit button not found")
    return False

# ─── SHORT ANSWER / PARAGRAPH FILLER (finds by index on current page) ────────

def fill_text_by_index(driver, index: int, value: str):
    """
    Fill the nth (0-indexed) textarea or text input on the current page.
    Used for open-ended questions when aria-label matching is unreliable.
    """
    if not value or str(value).strip().lower() in ("nan", ""):
        return
    textareas = driver.find_elements(By.XPATH, "//textarea")
    text_inputs = driver.find_elements(By.XPATH, "//input[@type='text']")
    fields = textareas + text_inputs
    if index < len(fields):
        fields[index].clear()
        fields[index].send_keys(str(value))
    else:
        print(f"    ⚠  Text field index {index} not found (only {len(fields)} fields)")


# ─── MAIN FILL FUNCTION ───────────────────────────────────────────────────────

def fill_likert_section(driver, col_list, short_labels):
    """
    Fill one page of Likert-scale matrix questions.
    col_list: list of full CSV column names for this section.
    short_labels: list of short row labels as they appear in the form.
    row: the CSV row dict.
    """
    # This function is called with row already in scope (see fill_row).
    pass  # implemented inline in fill_row for clarity


def fill_row(driver, row: dict, row_num: int):
    """Open the form and fill one complete submission."""
    print(f"\n{'='*60}")
    print(f"  Row {row_num}: {row.get(COL_GENDER,'?')} | {row.get(COL_AGE,'?')}")
    print(f"{'='*60}")

    driver.get(FORM_URL)
    wait_for(driver, (By.XPATH, "//div[@role='radio'] | //div[@role='checkbox']"))
    time.sleep(1.5)

    # ── PAGE 1: Demographics ─────────────────────────────────────────────────
    print("  [Page 1] Demographics")

    click_radio_or_checkbox(driver, str(row[COL_GENDER]).strip())
    click_radio_or_checkbox(driver, str(row[COL_AGE]).strip())
    click_radio_or_checkbox(driver, str(row[COL_STUDY_LEVEL]).strip())
    click_radio_or_checkbox(driver, str(row[COL_ATTENDANCE]).strip())
    click_radio_or_checkbox(driver, str(row[COL_DEVICE]).strip())
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 2: Teacher–Student Interaction ──────────────────────────────────
    print("  [Page 2] Teacher–Student Interaction")
    short_tsi = [
        "My instructor responds to my questions promptly.",
        "My instructor provides clear explanations during online classes.",
        "I receive helpful feedback from my instructor on assignments.",
        "Communication with my instructor is easy in online classes.",
        "Instructor support improves my learning experience in online classes.",
    ]
    for col, label in zip(TSI_COLS, short_tsi):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 3: Technical Issues ─────────────────────────────────────────────
    print("  [Page 3] Technical Issues")
    short_tech = [
        "I experience internet connectivity problems during online classes.",
        "The online learning platform is easy to use.",
        "Technical problems affect my ability to participate in online classes.",
        "I receive adequate technical support when I face technical issues.",
        "Technical issues reduce my satisfaction with online learning.",
    ]
    for col, label in zip(TECH_COLS, short_tech):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 4: Course Content & Instructional Design ─────────────────────────
    print("  [Page 4] Course Content & Instructional Design")
    short_content = [
        "Course materials provided online are well organized.",
        "The learning objectives of online courses are clearly explained.",
        "Online course content helps me understand the subject effectively.",
        "The assignments and activities support my learning.",
        "The course structure makes online learning easy to follow.",
    ]
    for col, label in zip(CONTENT_COLS, short_content):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 5: Flexibility of Online Learning ────────────────────────────────
    print("  [Page 5] Flexibility of Online Learning")
    short_flex = [
        "Online learning allows me to study at convenient times.",
        "I can easily access course materials anytime.",
        "Online learning helps me manage my time effectively.",
        "Flexibility in online learning improves my learning experience.",
        "I prefer online learning because of its flexibility.",
    ]
    for col, label in zip(FLEX_COLS, short_flex):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 6: Student Engagement ────────────────────────────────────────────
    print("  [Page 6] Student Engagement")
    short_engage = [
        "I actively participate in online class discussions.",
        "Online classes encourage interaction with other students.",
        "Group activities or discussions improve my learning experience.",
        "I feel engaged during online learning sessions.",
        "Online learning motivates me to participate in course activities.",
    ]
    for col, label in zip(ENGAGE_COLS, short_engage):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 7: Student Satisfaction ─────────────────────────────────────────
    print("  [Page 7] Student Satisfaction")
    short_satis = [
        "Overall, I am satisfied with online learning.",
        "Online learning meets my learning expectations.",
        "I would recommend online learning to other students.",
        "I would like to continue using online learning in the future.",
        "Online learning is effective for my education.",
    ]
    for col, label in zip(SATIS_COLS, short_satis):
        val = str(row.get(col, "")).strip()
        click_radio_in_matrix(driver, label, val)
    click_next(driver)
    time.sleep(1.5)

    # ── PAGE 8: Tools + Open-Ended Questions ─────────────────────────────────
    print("  [Page 8] Tools & Open-Ended Questions")

    # Multi-select checkboxes for online tools
    tools_val = str(row.get(COL_TOOLS, "")).strip()
    if tools_val and tools_val.lower() != "nan":
        # CSV stores multiple values separated by ", "
        selected_tools = [t.strip() for t in tools_val.split(",") if t.strip()]
        for tool in selected_tools:
            click_radio_or_checkbox(driver, tool)

    # Open-ended text questions (2 textarea fields on this page)
    challenge = str(row.get(COL_CHALLENGE, "")).strip()
    change    = str(row.get(COL_CHANGE, "")).strip()

    if challenge and challenge.lower() != "nan":
        fill_text_by_index(driver, 0, challenge)
    if change and change.lower() != "nan":
        fill_text_by_index(driver, 1, change)

    # Submit
    success = click_submit(driver)
    if success:
        print(f"  ✅  Row {row_num} submitted successfully!")
    else:
        print(f"  ❌  Row {row_num} submission may have failed.")

    time.sleep(DELAY_BETWEEN_ROWS)


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Auto-fill Google Form from CSV")
    parser.add_argument("--csv",      default=CSV_PATH, help="Path to CSV file")
    parser.add_argument("--start",    type=int, default=0,   help="Start row index (0-based)")
    parser.add_argument("--end",      type=int, default=None, help="End row index (exclusive), default=all")
    parser.add_argument("--headless", action="store_true",   help="Run browser in headless mode")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    total = len(df)
    end   = args.end if args.end is not None else total
    rows  = df.iloc[args.start:end]

    print(f"\n📋 Loaded {total} rows from '{args.csv}'")
    print(f"🚀 Filling rows {args.start} to {end - 1} ({len(rows)} submissions)\n")

    driver = make_driver(args.headless)

    try:
        for i, (_, row) in enumerate(rows.iterrows(), start=args.start):
            try:
                fill_row(driver, row.to_dict(), i + 1)
            except Exception as e:
                print(f"\n  ❌  Error on row {i + 1}: {e}")
                print("     Continuing to next row...\n")
                # Take a screenshot for debugging
                try:
                    driver.save_screenshot(f"error_row_{i+1}.png")
                    print(f"     Screenshot saved: error_row_{i+1}.png")
                except Exception:
                    pass
    finally:
        driver.quit()
        print("\n✅ All done! Browser closed.")


if __name__ == "__main__":
    main()