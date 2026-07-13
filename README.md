# Car review scraper

`scrape_car_reviews.py` uses public ProductReview HTML with `requests` and
BeautifulSoup only; it does not use Selenium, Playwright, or APIs.

## HTML selectors verified

The inspected live listing HTML uses these selectors/attributes:

- Review card: `div.submission[id^="review-"]`
- Review content: `div.QxBrJp` within the card
- Rating: an element whose `style` includes `--pr-rating-score`
- Date: `time[datetime]`
- Brand/model: product JSON-LD (`script[type="application/ld+json"]`) and `h1`

The output has these columns: `review_text`, `rating`, `car_brand`,
`car_model`, and `date`. ProductReview does not supply separate review-title,
pros, or cons fields, so those columns were deliberately removed.

## Run in VS Code

1. Open the `NLP_new_project` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Install the three dependencies:

   ```powershell
   python -m pip install requests beautifulsoup4 pandas
   ```

4. Run the scraper:

   ```powershell
   python scrape_car_reviews.py
   ```

The script prints progress such as `Scraped 100/2000 reviews` and writes
`car_reviews.csv` in this folder. It visits each listing page in rounds (all
brands on page 1 before any page 2), which produces a more diverse collection
than scraping one brand at a time. Change `TARGET_REVIEWS` near the top of the
script if a different dataset size is needed.
