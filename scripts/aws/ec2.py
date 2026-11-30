"""Start, stop, or inspect the existing CS230 worker; never allocate a new instance."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / '.colab/aws/instance.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'start', 'stop'])
    args = parser.parse_args()
    state = json.loads(STATE.read_text())
    iid = state['instance_id']
    base = ['aws', '--profile', state['profile'], '--region', state['region'], 'ec2']
    if args.action in ['start', 'stop']:
        subprocess.run(base + [args.action+'-instances', '--instance-ids', iid], check=True)
        subprocess.run(base + ['wait', 'instance-running' if args.action=='start' else 'instance-stopped', '--instance-ids', iid], check=True)
    result = json.loads(subprocess.check_output(base + ['describe-instances', '--instance-ids', iid, '--output', 'json']))
    instance = result['Reservations'][0]['Instances'][0]
    state.update(status=instance['State']['Name'], public_ip=instance.get('PublicIpAddress'))
    STATE.write_text(json.dumps(state, indent=2)+'\n')
    print(json.dumps({k:state.get(k) for k in ['instance_id','instance_type','status','public_ip','region']}, indent=2))


if __name__ == '__main__':
    main()
