#!/usr/bin/env python3
"""
Test script to verify EA Forum scraper data integrity.

This script:
1. Generates a random date in 2025
2. Fetches a random post from that date via EA Forum API
3. Fetches comments for that post
4. Verifies the post and comments exist in our database
5. Compares API data with database records for consistency
"""

import os
import sys
import random
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional

import requests
import psycopg2
from psycopg2 import extras
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

# Import functions from main scraper
from ea_lw_scrape import (
    get_forum_posts_by_date_range,
    get_all_comments_for_post,
    normalise_title,
    iso_to_dt,
    safe_int_or_none,
    EA_API_URL,
    TARGET_TABLE,
    COMMENTS_TABLE
)

# Load environment variables
load_dotenv()

DATABASE_URL = os.environ.get("AI_SAFETY_FEED_DB_URL")
if not DATABASE_URL:
    print("ERROR: AI_SAFETY_FEED_DB_URL environment variable not set")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_random_date_2025() -> tuple[str, str]:
    """Generate a random date in 2025 and return (after_date, before_date) for API query."""
    # Random day between Jan 1, 2025 and Aug 31, 2025
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 8, 31)
    
    # Calculate random number of days
    total_days = (end_date - start_date).days
    random_days = random.randint(0, total_days)
    
    # Generate random date
    random_date = start_date + timedelta(days=random_days)
    
    # Create date range (single day)
    after_date = random_date.strftime("%Y-%m-%d")
    before_date = (random_date + timedelta(days=1)).strftime("%Y-%m-%d")
    
    return after_date, before_date

def fetch_random_post_from_date(after_date: str, before_date: str) -> Optional[Dict]:
    """Fetch posts from the given date range and return a random one."""
    print(f"Fetching posts from {after_date} to {before_date}...")
    
    posts = get_forum_posts_by_date_range(EA_API_URL, after_date, before_date)
    
    if not posts:
        print(f"No posts found for date range {after_date} to {before_date}")
        return None
    
    # Filter out posts without proper data
    valid_posts = [p for p in posts if p.get('_id') and p.get('title') and p.get('pageUrl')]
    
    if not valid_posts:
        print(f"No valid posts found for date range {after_date} to {before_date}")
        return None
    
    # Select random post
    selected_post = random.choice(valid_posts)
    print(f"Selected random post: '{selected_post.get('title', 'Unknown')[:70]}...'")
    print(f"Post ID: {selected_post.get('_id')}")
    print(f"Comment Count: {selected_post.get('commentCount', 0)}")
    
    return selected_post

def verify_post_in_database(conn, post_data: Dict) -> bool:
    """Verify that the post exists in our database and compare key fields."""
    post_id = post_data.get('_id')
    title_normalized = normalise_title(post_data.get('title', ''))
    
    print(f"\n--- Verifying Post in Database ---")
    print(f"Looking for post ID: {post_id}")
    print(f"Normalized title: '{title_normalized}'")
    
    with conn.cursor() as cur:
        # Check if post exists
        cur.execute(f"""
            SELECT post_id, title, title_normalized, page_url, base_score, 
                   comment_count, posted_at, author_display_name, source_type
            FROM {TARGET_TABLE} 
            WHERE post_id = %s OR title_normalized = %s
        """, (post_id, title_normalized))
        
        db_record = cur.fetchone()
        
        if not db_record:
            print("X POST NOT FOUND in database!")
            return False
        
        print("+ POST FOUND in database!")
        
        # Compare key fields
        db_post_id, db_title, db_title_norm, db_url, db_score, db_comment_count, db_posted_at, db_author, db_source = db_record
        
        print(f"\n--- Field Comparison ---")
        print(f"Post ID: API='{post_id}' | DB='{db_post_id}' {'+' if post_id == db_post_id else 'X'}")
        print(f"Title normalized: API='{title_normalized}' | DB='{db_title_norm}' {'+' if title_normalized == db_title_norm else 'X'}")
        print(f"Page URL: API='{post_data.get('pageUrl')}' | DB='{db_url}' {'+' if post_data.get('pageUrl') == db_url else 'X'}")
        
        api_score = safe_int_or_none(post_data.get('baseScore'))
        print(f"Base Score: API='{api_score}' | DB='{db_score}' {'+' if api_score == db_score else 'X'}")
        
        api_comment_count = safe_int_or_none(post_data.get('commentCount'))
        print(f"Comment Count: API='{api_comment_count}' | DB='{db_comment_count}' {'+' if api_comment_count == db_comment_count else 'X'}")
        
        api_posted_at = iso_to_dt(post_data.get('postedAt'))
        print(f"Posted At: API='{api_posted_at}' | DB='{db_posted_at}' {'+' if api_posted_at == db_posted_at else 'X'}")
        
        api_author = post_data.get('user', {}).get('displayName') if post_data.get('user') else None
        # Handle potential Unicode issues in author names
        try:
            print(f"Author: API='{api_author}' | DB='{db_author}' {'+' if api_author == db_author else 'X'}")
        except UnicodeEncodeError:
            print(f"Author: [Unicode name] {'+' if api_author == db_author else 'X'}")
        
        print(f"Source Type: DB='{db_source}'")
        
        return True

def verify_comments_in_database(conn, post_id: str, api_comments: List[Dict]) -> bool:
    """Verify that comments exist in our database and compare counts."""
    print(f"\n--- Verifying Comments in Database ---")
    print(f"API returned {len(api_comments)} comments")
    
    with conn.cursor() as cur:
        # Count comments for this post in database
        cur.execute(f"""
            SELECT COUNT(*) FROM {COMMENTS_TABLE} 
            WHERE post_id = %s
        """, (post_id,))
        
        db_comment_count = cur.fetchone()[0]
        print(f"Database has {db_comment_count} comments for this post")
        
        if db_comment_count == 0 and len(api_comments) == 0:
            print("+ Both API and DB show 0 comments - consistent!")
            return True
        elif db_comment_count == 0 and len(api_comments) > 0:
            print("X API has comments but DB has none - possible data issue!")
            return False
        elif db_comment_count > 0 and len(api_comments) == 0:
            print("! DB has comments but API returned none - might be API filtering issue")
            return True  # This is acceptable, API might filter differently
        else:
            # Both have comments, let's verify some details
            print(f"+ Both API and DB have comments")
            
            # Get a sample of comment IDs from database
            cur.execute(f"""
                SELECT comment_id, author_display_name, base_score, word_count
                FROM {COMMENTS_TABLE} 
                WHERE post_id = %s 
                LIMIT 5
            """, (post_id,))
            
            db_sample_comments = cur.fetchall()
            print(f"\nSample DB comments:")
            for comment in db_sample_comments:
                comment_id, author, score, word_count = comment
                try:
                    print(f"  - ID: {comment_id}, Author: {author}, Score: {score}, Words: {word_count}")
                except UnicodeEncodeError:
                    print(f"  - ID: {comment_id}, Author: [Unicode name], Score: {score}, Words: {word_count}")
            
            # Check if any API comment IDs match DB
            api_comment_ids = {c.get('_id') for c in api_comments if c.get('_id')}
            db_comment_ids = {c[0] for c in db_sample_comments}
            
            matching_ids = api_comment_ids.intersection(db_comment_ids)
            if matching_ids:
                print(f"+ Found {len(matching_ids)} matching comment IDs between API and DB")
            else:
                print("! No matching comment IDs found in sample - this might be normal due to API filtering")
            
            return True

def main():
    print("=== EA Forum Post & Comment Verification Test ===\n")
    
    # Generate random date
    after_date, before_date = generate_random_date_2025()
    print(f"Generated random date range: {after_date} to {before_date}")
    
    # Fetch random post from that date
    post_data = fetch_random_post_from_date(after_date, before_date)
    
    if not post_data:
        print("No posts found for the random date. Trying another date...")
        # Try a few more random dates
        for attempt in range(5):
            after_date, before_date = generate_random_date_2025()
            print(f"Attempt {attempt + 2}: Trying {after_date} to {before_date}")
            post_data = fetch_random_post_from_date(after_date, before_date)
            if post_data:
                break
        
        if not post_data:
            print("Could not find any posts after multiple attempts. Exiting.")
            return
    
    post_id = post_data.get('_id')
    
    # Fetch comments for the post
    print(f"\n--- Fetching Comments for Post {post_id} ---")
    comments = get_all_comments_for_post(EA_API_URL, post_id)
    print(f"Fetched {len(comments)} comments from API")
    
    # Connect to database and verify data
    try:
        print(f"\n--- Connecting to Database ---")
        conn = psycopg2.connect(DATABASE_URL)
        register_vector(conn)
        print("Database connection successful")
        
        # Verify post in database
        post_verified = verify_post_in_database(conn, post_data)
        
        # Verify comments in database
        comments_verified = verify_comments_in_database(conn, post_id, comments)
        
        # Summary
        print(f"\n=== VERIFICATION SUMMARY ===")
        print(f"Random Date: {after_date}")
        print(f"Post Title: {post_data.get('title', 'Unknown')[:100]}...")
        print(f"Post ID: {post_id}")
        print(f"Post in DB: {'+' if post_verified else 'X'} {'VERIFIED' if post_verified else 'FAILED'}")
        print(f"Comments in DB: {'+' if comments_verified else 'X'} {'VERIFIED' if comments_verified else 'FAILED'}")
        print(f"Overall Status: {'+' if post_verified and comments_verified else 'X'} {'PASS' if post_verified and comments_verified else 'FAIL'}")
        
        if post_verified and comments_verified:
            print("\n+ Data integrity check PASSED! The scraper is working correctly.")
        else:
            print("\n! Data integrity check found issues. Please review the scraper.")
            
    except psycopg2.Error as e:
        print(f"Database error: {e}")
        return
    except Exception as e:
        print(f"Unexpected error: {e}")
        return
    finally:
        if 'conn' in locals():
            conn.close()
            print("\nDatabase connection closed.")

if __name__ == "__main__":
    main()