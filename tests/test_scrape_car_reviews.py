import unittest

from scrape_car_reviews import page_url_for


class ScrapeCarReviewsTests(unittest.TestCase):
    def test_page_url_for_first_page(self):
        self.assertEqual(page_url_for("https://example.com/listings/ford-focus", 1), "https://example.com/listings/ford-focus")

    def test_page_url_for_subsequent_pages(self):
        self.assertEqual(page_url_for("https://example.com/listings/ford-focus", 2), "https://example.com/listings/ford-focus?page=2")

    def test_page_url_for_query_string_pages(self):
        self.assertEqual(page_url_for("https://example.com/listings/ford-focus?sort=latest", 3), "https://example.com/listings/ford-focus?sort=latest&page=3")


if __name__ == "__main__":
    unittest.main()
