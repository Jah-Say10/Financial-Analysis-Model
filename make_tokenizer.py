import sys
from common import load_rows, build_tokenizer
build_tokenizer(load_rows(sys.argv[1]))
