#!/usr/bin/env python3
from pathlib import Path
import argparse, json
from turntaking.revision_statistics.final_partner_controlled_lmeeeg import run

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('configs/revision/final_partner_controlled_lmeeeg_v1.yaml'))
    args=parser.parse_args()
    print(json.dumps(run(args.config),indent=2,sort_keys=True,default=str))
if __name__=='__main__': main()
