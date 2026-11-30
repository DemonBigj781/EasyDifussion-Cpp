import os
import argparse
import sys

# The config file is in the same directory as this script
config_directory = os.path.dirname(__file__)

parser = argparse.ArgumentParser(description='Get values from config file')
parser.add_argument('--default', dest='default', action='store',
                     help='default value, to be used if the setting is not defined in the config file')
parser.add_argument('key', metavar='key', nargs='+',
                    help='config key to return')

args = parser.parse_args()

root = os.path.abspath(os.path.join(config_directory, ".."))
sys.path.insert(0, os.path.join(root, "ui"))
from settings_store import load
config = load(root)

for k in args.key:
    if k in config:
        config = config[k]
    else:
        if args.default != None:
            print(args.default)
            exit()

print(config)
