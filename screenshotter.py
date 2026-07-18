from playwright.sync_api import sync_playwright
import time
import os

def capture_screenshots():
    output_dir = "screenshots"
    os.makedirs(output_dir, exist_ok=True)
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        print("Navigating to http://localhost:8501")
        page.goto("http://localhost:8501")
        
        print("Waiting for Streamlit app to load...")
        page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=30000)
        time.sleep(5)  # Wait for charts and metrics to render
        
        print("Taking full page screenshot...")
        page.screenshot(path=f"{output_dir}/1_full_dashboard.png", full_page=True)
        
        print("Taking hero screenshot...")
        page.screenshot(path=f"{output_dir}/2_hero_dashboard.png", full_page=False)
        
        print("Taking sidebar screenshot...")
        sidebar = page.locator('[data-testid="stSidebar"]')
        if sidebar.is_visible():
            sidebar.screenshot(path=f"{output_dir}/3_sidebar_features.png")
            
        print("Screenshots successfully saved in the 'screenshots' folder!")
        browser.close()

if __name__ == "__main__":
    capture_screenshots()
