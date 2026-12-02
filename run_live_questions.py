#!/usr/bin/env python3
"""
Run three live questions through the pipeline and report results.
"""

import json
import time
from pipeline import Pipeline

# Initialize pipeline with ollama planner
pipeline = Pipeline(planner="ollama")

questions = [
    "What is the difference between BMW and Ford Bronco driver assistance?",
    "What is the difference between Brake Support and Automatic Emergency Braking in the Ford Bronco?",
    "What responsibilities does the Toyota Land Cruiser driver retain when using driving assistance?",
]

print("=" * 80)
print("LIVE QUESTION TESTING")
print("=" * 80)

for i, question in enumerate(questions, 1):
    print(f"\n{'='*80}")
    print(f"QUESTION {i}: {question}")
    print(f"{'='*80}")
    
    started = time.perf_counter()
    try:
        record = pipeline.ask(question, history=[], cancelled=lambda: False, enhanced=True)
        elapsed = time.perf_counter() - started
        
        print(f"\n--- RESULT ---")
        print(f"Answer backend: {record.get('answer_backend')}")
        print(f"Natural generation accepted: {record.get('natural_generation_accepted')}")
        print(f"Natural fallback reason: {record.get('natural_fallback_reason', 'N/A')}")
        print(f"Processing time: {elapsed:.2f} s")
        print(f"Retrieval time: {record.get('retrieval_seconds', 0):.2f} s")
        print(f"Natural verification time: {record.get('natural_verification_seconds', 0):.2f} s")
        
        print(f"\n--- GENERATED ANSWER ---")
        print(record.get('answer', 'NO ANSWER'))
        
        print(f"\n--- CITATIONS ---")
        for cite in record.get('citations', []):
            print(f"  {cite}")
            
        print(f"\n--- VERIFICATION DETAILS ---")
        if 'natural_claim_checks' in record:
            for check in record['natural_claim_checks']:
                print(f"  Text: {check['text'][:100]}...")
                print(f"  Fact IDs: {check['requested_fact_ids']}")
                print(f"  Accepted: {check['accepted']}")
                for c in check['checks']:
                    if c['rejection']:
                        print(f"    REJECTED: {c['rejection']}")
                    else:
                        print(f"    ACCEPTED: entailment={c['scores']['entailment']:.3f}, contradiction={c['scores']['contradiction']:.3f}")
        
        if 'natural_qualification_omissions' in record and record['natural_qualification_omissions']:
            print(f"\n--- QUALIFICATION OMISSIONS ---")
            for omit in record['natural_qualification_omissions']:
                print(f"  Fact {omit['fact_id']}: {omit['qualification']}")
        
        # Check factual accuracy by looking at facts used
        print(f"\n--- FACTS USED ---")
        for fid, fact in record.get('facts', {}).items():
            print(f"  {fid}: {fact.get('feature', 'N/A')} ({fact.get('dimension', 'N/A')})")
            print(f"    {fact['text'][:150]}...")
            
    except Exception as e:
        elapsed = time.perf_counter() - started
        print(f"\nERROR after {elapsed:.2f}s: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print("LIVE QUESTION TESTING COMPLETE")
print(f"{'='*80}")
