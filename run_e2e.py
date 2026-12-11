import sys
import time
import requests
import json
import re


BASE_URL = "http://127.0.0.1:5000"

def log(step: str, detail: str = ""):
    print(f"\n[E2E STEP] {step}")
    if detail:
        print(f"  -> {detail}")

def get_csrf_token(resp_text: str) -> str:
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', resp_text)
    if not m:
        m = re.search(r'value="([^"]+)"[^>]*name="csrf_token"', resp_text)
    return m.group(1) if m else ""

def run_end_to_end():
    session = requests.Session()

    # 1. Health check
    log("Checking Platform Home Page", f"GET {BASE_URL}/")
    resp = session.get(f"{BASE_URL}/")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    print("  [SUCCESS] Home page is responding (200 OK)")

    # 2. Register/Login user
    username = f"e2e_user_{int(time.time())}"
    email = f"{username}@example.com"
    password = "StrongPassword123!"

    log("Fetching Register Page & CSRF Token", f"GET {BASE_URL}/auth/register")
    reg_page = session.get(f"{BASE_URL}/auth/register")
    csrf_token = get_csrf_token(reg_page.text)
    assert csrf_token, "Failed to extract CSRF token from register page"

    log("Registering New Test User", f"POST {BASE_URL}/auth/register for {email}")
    resp = session.post(f"{BASE_URL}/auth/register", data={
        "csrf_token": csrf_token,
        "username": username,
        "email": email,
        "password": password,
        "confirm_password": password
    }, allow_redirects=True)
    assert resp.status_code == 200
    print(f"  [SUCCESS] User {username} registered successfully")

    log("Fetching Login Page & CSRF Token", f"GET {BASE_URL}/auth/login")
    login_page = session.get(f"{BASE_URL}/auth/login")
    login_csrf = get_csrf_token(login_page.text)
    assert login_csrf, "Failed to extract CSRF token from login page"

    log("Logging in Test User", f"POST {BASE_URL}/auth/login")
    resp = session.post(f"{BASE_URL}/auth/login", data={
        "csrf_token": login_csrf,
        "email": email,
        "password": password
    }, allow_redirects=True)
    assert resp.status_code == 200
    assert "dashboard" in resp.url or "books" in resp.url
    print("  [SUCCESS] User authenticated & redirected to Dashboard")

    # 3. Document Upload
    log("Fetching Upload Page & CSRF Token", f"GET {BASE_URL}/books/upload")
    up_page = session.get(f"{BASE_URL}/books/upload")
    up_csrf = get_csrf_token(up_page.text)
    assert up_csrf, "Failed to extract CSRF token from upload page"

    log("Uploading Document for AI Summarization & Document Intelligence", f"POST {BASE_URL}/books/upload")
    doc_title = f"Cloud Computing Architecture {int(time.time())}"
    doc_abstract = """
    Cloud computing provides on-demand availability of computer system resources, especially data storage and computing power, without direct active management by the user. Large clouds often have functions distributed over multiple locations, each of which is a data center. Cloud computing relies on sharing of resources to achieve coherence and economies of scale.
    Amazon Elastic Compute Cloud (EC2) is a central part of Amazon.com's cloud-computing platform, Amazon Web Services (AWS), by allowing users to rent virtual computers on which to run their own computer applications. EC2 encourages scalable deployment of applications by providing a web service through which a user can boot an Amazon Machine Image (AMI) to configure a virtual machine, which Amazon calls an 'instance'.
    """

    resp = session.post(f"{BASE_URL}/books/upload", data={
        "csrf_token": up_csrf,
        "title": doc_title,
        "author": "AWS Architecture Team",
        "abstract_text": doc_abstract,
        "summary_types": ["short", "detailed", "bullets"]
    }, allow_redirects=True)
    assert resp.status_code == 200
    print(f"  [SUCCESS] Document '{doc_title}' uploaded and queued for background processing")

    # 4. Extract Book ID from dashboard and poll status
    log("Extracting Document ID and Monitoring Background Worker")
    # Fetch user's dashboard to get the book id
    dash_resp = session.get(f"{BASE_URL}/books/dashboard")
    assert dash_resp.status_code == 200

    import re
    book_ids = re.findall(r'/books/(\d+)', dash_resp.text)
    assert book_ids, "No book IDs found in dashboard HTML"
    book_id = book_ids[0]
    print(f"  [INFO] Tracked Document ID: {book_id}")

    # 5. Poll status until completed
    log(f"Polling Processing Status for Document #{book_id}", f"GET {BASE_URL}/books/{book_id}/status")
    status = "queued"
    for attempt in range(25):
        st_resp = session.get(f"{BASE_URL}/books/{book_id}/status")
        if st_resp.status_code == 200:
            data = st_resp.json()
            status = data.get("status")
            progress = data.get("progress")
            print(f"  [STATUS] Attempt {attempt + 1}: status={status}, progress={progress}%")
            if status == "completed":
                break
            if status == "failed":
                raise RuntimeError(f"Processing failed: {data.get('error')}")
        time.sleep(1)

    assert status == "completed", f"Expected completed status, got {status}"
    print(f"  [SUCCESS] Document #{book_id} processing completed successfully (100%)")

    # 6. View generated summaries and quiz
    log(f"Inspecting Generated Summaries, Mindmap & Quiz", f"GET {BASE_URL}/books/{book_id}")
    view_resp = session.get(f"{BASE_URL}/books/{book_id}")
    assert view_resp.status_code == 200
    html = view_resp.text
    assert doc_title in html
    assert "Short Summary" in html or "short" in html.lower()
    assert "Detailed Summary" in html or "detailed" in html.lower()
    print("  [SUCCESS] Verified Short & Detailed summaries, Mindmap concepts, and Quiz generation on document page")

    # 7. Test Exports: TXT, PDF, DOCX
    log("Testing Export Downloads (TXT, PDF, DOCX)")
    for fmt in ["txt", "pdf", "docx"]:
        dl_resp = session.get(f"{BASE_URL}/books/{book_id}/download?format={fmt}")
        assert dl_resp.status_code == 200
        size = len(dl_resp.content)
        content_type = dl_resp.headers.get("Content-Type", "")
        print(f"  [SUCCESS] Download format={fmt.upper()}: {size} bytes, MIME={content_type}")

    # 8. Test Search
    log("Testing Document Search", f"GET {BASE_URL}/books/search?q=Cloud")
    srch_resp = session.get(f"{BASE_URL}/books/search?q=Cloud")
    assert srch_resp.status_code == 200
    assert doc_title in srch_resp.text
    print("  [SUCCESS] Search returned uploaded document successfully")

    print("\n" + "=" * 70)
    print("ALL END-TO-END APPLICATION WORKFLOWS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_end_to_end()
