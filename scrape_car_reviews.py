"""Scrape ProductReview car reviews into car_reviews.csv.

Only public HTML is requested.  This script does not use browser automation or
site APIs.  Please use a modest target and respect ProductReview's terms of use
and robots.txt when running it.
"""

import random
import re
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://www.productreview.com.au"
CATEGORY_URL = BASE_URL + "/c/cars"
OUTPUT_FILE = "car_reviews.csv"
# A larger default dataset. The crawl is round-robin across listings so this
# target is spread across brands instead of being dominated by the first brand.
TARGET_REVIEWS = 2000
MAX_LISTINGS = 80
MAX_PAGES_PER_LISTING = 20
MAX_CATEGORY_PAGES = 4
REQUEST_DELAY_SECONDS = 1.2
MAX_RETRIES = 5
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

HEADERS = {
    "Accept-Language": "en-AU,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": BASE_URL + "/",
}

USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
]

COLUMNS = [
    "review_text",
    "rating",
    "car_brand",
    "car_model",
    "date",
]


def clean_text(value):
    """Convert a tag or string to one normalized line of text."""
    if value is None:
        return ""
    if hasattr(value, "get_text"):
        value = value.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", str(value).replace("\xa0", " ")).strip()


def build_headers():
    headers = dict(HEADERS)
    headers["User-Agent"] = random.choice(USER_AGENTS)
    return headers


def page_url_for(listing_url, page):
    """Build the URL for a listing page while preserving any existing query string."""
    if page <= 1:
        return listing_url

    parts = urlsplit(listing_url)
    query_params = dict(parse_qsl(parts.query, keep_blank_values=True))
    query_params["page"] = str(page)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query_params), parts.fragment))


def get_soup(session, url, max_retries=MAX_RETRIES):
    """Return parsed HTML, or None when a request cannot be used."""
    for attempt in range(1, max_retries + 1):
        try:
            time.sleep(REQUEST_DELAY_SECONDS)
            response = session.get(url, timeout=30, headers=build_headers())
            if response.status_code in RETRYABLE_STATUS_CODES:
                raise requests.HTTPError("{} for {}".format(response.status_code, url))
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except requests.RequestException as exc:
            if attempt >= max_retries:
                print("Request failed for {}: {}".format(url, exc))
                return None
            backoff = REQUEST_DELAY_SECONDS * attempt + random.uniform(0.2, 0.6)
            print("Retrying {} in {:.1f}s after {}".format(url, backoff, exc))
            time.sleep(backoff)
    return None


def listing_urls(category_soup):
    """Find car product pages from the Cars category page."""
    urls = []
    seen = set()
    for link in category_soup.select('a[href*="/listings/"]'):
        href = link.get("href", "")
        if not href or "/write-review" in href:
            continue
        url = href if href.startswith("http") else BASE_URL + href
        url = url.split("?")[0]
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def car_details(listing_soup):
    """Get brand and model from the listing JSON-LD and visible H1."""
    heading = clean_text(listing_soup.select_one("h1"))
    brand = ""

    # The product schema is included in the HTML, not fetched from an API.
    for script in listing_soup.select('script[type="application/ld+json"]'):
        match = re.search(r'"brand"\s*:\s*\{[^}]*"name"\s*:\s*"([^"]+)"', script.get_text())
        if match:
            brand = clean_text(match.group(1))
            break

    if not brand and heading:
        brand = heading.split()[0]

    model = heading
    if brand and model.lower().startswith(brand.lower()):
        model = model[len(brand):].strip()
    # Product headings can include a release range, e.g. "(1999-2026)".
    model = clean_text(re.sub(r"\s*\([^)]*\)\s*", " ", model))
    return brand, model


def rating_from_card(card):
    """Read the CSS custom property used by ProductReview's star control."""
    rating_tag = card.select_one('[style*="--pr-rating-score"]')
    if rating_tag is None:
        return None
    match = re.search(r"--pr-rating-score\s*:\s*([1-5](?:\.0+)?)", rating_tag.get("style", ""))
    return float(match.group(1)) if match else None


def review_text_from_card(card):
    """Join every review paragraph, including content behind 'Read more'."""
    body = card.select_one("div.QxBrJp")
    if body is None:
        return ""
    for control in body.select('[title="Click to read more"]'):
        control.decompose()
    return clean_text(body)


def extract_reviews(listing_soup, brand, model):
    """Extract records from semantic review cards in one server-rendered page."""
    records = []
    for card in listing_soup.select('div.submission[id^="review-"]'):
        review_id = card.get("id", "")
        review_text = review_text_from_card(card)
        date_tag = card.select_one("time[datetime]")
        date = date_tag.get("datetime", "") if date_tag else ""
        rating = rating_from_card(card)

        # Skip non-review placeholders and retain missing individual fields as blank.
        if not review_id or not review_text:
            continue
        records.append(
            {
                "_id": review_id,
                "review_text": review_text,
                "rating": rating,
                "car_brand": brand,
                "car_model": model,
                "date": date,
            }
        )
    return records


def scrape(target=TARGET_REVIEWS):
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(total=MAX_RETRIES, backoff_factor=0.8, status_forcelist=list(RETRYABLE_STATUS_CODES), allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    category_soup = get_soup(session, CATEGORY_URL)
    if category_soup is None:
        return pd.DataFrame(columns=COLUMNS)

    urls = []
    seen_urls = set()
    for category_page in range(1, MAX_CATEGORY_PAGES + 1):
        category_url = CATEGORY_URL if category_page == 1 else page_url_for(CATEGORY_URL, category_page)
        category_soup = get_soup(session, category_url)
        if category_soup is None:
            continue
        for url in listing_urls(category_soup):
            if url not in seen_urls:
                seen_urls.add(url)
                urls.append(url)
        if len(urls) >= MAX_LISTINGS:
            break

    urls = urls[:MAX_LISTINGS]
    if not urls:
        print("No car listing URLs were found. The site's HTML may have changed.")
        return pd.DataFrame(columns=COLUMNS)

    all_reviews = []
    seen_ids = set()

    # Visit page 1 of every listing, then page 2 of every listing, etc.  This
    # creates a substantially more brand-diverse dataset than exhausting one
    # listing before moving to the next.
    active_urls = list(urls)
    for page in range(1, MAX_PAGES_PER_LISTING + 1):
        if len(all_reviews) >= target or not active_urls:
            break
        next_active_urls = []
        for listing_url in active_urls:
            page_url = page_url_for(listing_url, page)
            soup = get_soup(session, page_url)
            if soup is None:
                continue

            brand, model = car_details(soup)
            page_reviews = extract_reviews(soup, brand, model)
            new_on_page = 0
            for review in page_reviews:
                review_id = review.pop("_id")
                if review_id not in seen_ids:
                    seen_ids.add(review_id)
                    all_reviews.append(review)
                    new_on_page += 1
                    if len(all_reviews) >= target:
                        break

            print("Scraped {}/{} reviews".format(len(all_reviews), target))
            # A repeated/empty page means this listing has no further pagination.
            if page_reviews and new_on_page > 0 and len(all_reviews) < target:
                next_active_urls.append(listing_url)
            if len(all_reviews) >= target:
                break
        active_urls = next_active_urls

    frame = pd.DataFrame(all_reviews, columns=COLUMNS)
    frame = frame.drop_duplicates(subset=["review_text", "car_brand", "car_model"])
    frame.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print("Saved {} unique reviews to {}".format(len(frame), OUTPUT_FILE))
    if len(frame) < target:
        print("Warning: only {} reviews were available before pagination ended.".format(len(frame)))
    return frame


if __name__ == "__main__":
    dataframe = scrape()
    print(dataframe.head())
