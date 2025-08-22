#!/usr/bin/env python3
"""
Bulk verification script that runs the random post verification 20 times
and outputs all results to a text file for review.
"""

import os
import sys
import subprocess
import datetime
from io import StringIO
import contextlib

def capture_verification_run(run_number: int) -> str:
    """Run the verification script once and capture its output."""
    try:
        # Run the verification script and capture output
        result = subprocess.run(
            [sys.executable, "test_random_post_verification.py"],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout per run
        )
        
        output = f"=== RUN #{run_number} ===\n"
        output += f"Exit Code: {result.returncode}\n"
        output += f"STDOUT:\n{result.stdout}\n"
        
        if result.stderr:
            output += f"STDERR:\n{result.stderr}\n"
        
        output += f"=== END RUN #{run_number} ===\n\n"
        
        return output
        
    except subprocess.TimeoutExpired:
        return f"=== RUN #{run_number} ===\nERROR: Timeout after 5 minutes\n=== END RUN #{run_number} ===\n\n"
    except Exception as e:
        return f"=== RUN #{run_number} ===\nERROR: {e}\n=== END RUN #{run_number} ===\n\n"

def main():
    print("Starting bulk verification test - running 20 iterations...")
    
    # Create output filename with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"verification_bulk_results_{timestamp}.txt"
    
    # Summary tracking
    successful_runs = 0
    failed_runs = 0
    verification_passes = 0
    verification_failures = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write("EA FORUM SCRAPER BULK VERIFICATION RESULTS\n")
        f.write("=" * 50 + "\n")
        f.write(f"Started: {datetime.datetime.now()}\n")
        f.write(f"Total runs: 20\n\n")
        
        # Run verification 20 times
        for run_num in range(1, 21):
            print(f"Running verification test {run_num}/20...")
            
            output = capture_verification_run(run_num)
            f.write(output)
            f.flush()  # Ensure output is written immediately
            
            # Parse results for summary
            if "Exit Code: 0" in output:
                successful_runs += 1
                if "+ PASS" in output:
                    verification_passes += 1
                elif "X FAIL" in output:
                    verification_failures += 1
            else:
                failed_runs += 1
        
        # Write summary
        f.write("\n" + "=" * 50 + "\n")
        f.write("BULK VERIFICATION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Completed: {datetime.datetime.now()}\n")
        f.write(f"Total runs attempted: 20\n")
        f.write(f"Successful script executions: {successful_runs}\n")
        f.write(f"Failed script executions: {failed_runs}\n")
        f.write(f"Verification PASSES: {verification_passes}\n")
        f.write(f"Verification FAILURES: {verification_failures}\n")
        f.write(f"Success rate: {(verification_passes/20)*100:.1f}%\n")
        
        if verification_passes == 20:
            f.write("\n🎉 ALL VERIFICATIONS PASSED! Scraper data integrity is excellent.\n")
        elif verification_passes >= 18:
            f.write(f"\n✅ Very good results - {verification_passes}/20 passed.\n")
        elif verification_passes >= 15:
            f.write(f"\n⚠️ Mostly good results - {verification_passes}/20 passed. Some issues may exist.\n")
        else:
            f.write(f"\n❌ Concerning results - only {verification_passes}/20 passed. Review needed.\n")
    
    print(f"\nBulk verification complete!")
    print(f"Results saved to: {output_file}")
    print(f"Summary:")
    print(f"  - Successful runs: {successful_runs}/20")
    print(f"  - Verification passes: {verification_passes}/20")
    print(f"  - Success rate: {(verification_passes/20)*100:.1f}%")

if __name__ == "__main__":
    main()