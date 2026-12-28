# Copyright 2022 The KubeEdge Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This script contains some common tools."""

import importlib
import os
import re
import sys
import time

from importlib import import_module
from inspect import getfullargspec
import yaml


def is_local_file(url):
    """Check if the url is a file and already exists locally."""
    return os.path.isfile(url)


def is_local_dir(url):
    """Check if the url is a dir and already exists locally."""
    return os.path.isdir(url)


def get_file_format(url):
    """Get file format of the url."""
    # Check if the url
    if os.path.basename(url) == "metadata.json":
        return "jsonforllm"

    # Check if the url
    return os.path.splitext(url)[-1][1:]

def get_choice_letter(text):
    """Get the option (A to D) chosen in a reply to a multiple choice question.

    Returns None when the reply does not name an option.
    """
    text = (text or "").strip()
    # a stated answer: "the answer is **B**", "Answer: B", "答案是B", "is option B"
    stated = re.findall(
        r"(?:\b(?:answer|choice)(?:\s+is)?|\bis(?=\s+option\b)|答案|\\boxed)[^A-Za-z]{0,10}"
        r"(?:\\boxed\{|\\text\{|option\s+)*([A-D])(?![A-Za-z])",
        text, flags=re.IGNORECASE)
    stated = [letter for letter in stated if letter.isupper()]
    if stated:
        return stated[-1]
    # only one option is written out: "D. Vitamin C"
    options = set(re.findall(r"^\W*([A-D])\s*[.):：、]", text, flags=re.MULTILINE))
    if len(options) == 1:
        return options.pop()
    # a letter on its own in the last line, except the article in "A number"
    alone = re.findall(
        r"(?<![A-Za-z])([B-D](?![A-Za-z])|A(?![A-Za-z]|\s+(?!is\b|because\b|since\b)[a-z]))",
        text.rsplit("\n", 1)[-1])
    return alone[-1] if alone else None


def parse_kwargs(func, **kwargs):
    """Get valid parameters of the func in kwargs."""
    if not callable(func):
        return kwargs
    need_kw = getfullargspec(func)
    if need_kw.varkw == 'kwargs':
        return kwargs
    return {k: v for k, v in kwargs.items() if k in need_kw.args}


def get_local_time():
    """Get local time."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def py2dict(url):
    """Convert py file to the dict."""
    if url.endswith('.py'):
        module_name = os.path.basename(url)[:-3]
        config_dir = os.path.dirname(url)
        sys.path.insert(0, config_dir)
        mod = import_module(module_name)
        sys.path.pop(0)
        raw_dict = {
            name: value
            for name, value in mod.__dict__.items()
            if not name.startswith('__')
        }
        sys.modules.pop(module_name)

        return raw_dict

    raise RuntimeError('config file must be the py format')


def yaml2dict(url):
    """Convert yaml file to the dict."""
    if url.endswith('.yaml') or url.endswith('.yml'):
        with open(url, "rb") as file:
            raw_dict = yaml.load(file, Loader=yaml.SafeLoader)

        return raw_dict

    raise RuntimeError('config file must be the yaml format')


def load_module(url):
    """Load python module."""
    module_path, module_name = os.path.split(url)
    if os.path.isfile(url):
        module_name = module_name.split(".")[0]

    sys.path.insert(0, module_path)
    try:
        importlib.import_module(module_name)
        sys.path.pop(0)
    except Exception as err:
        raise RuntimeError(f"load module(url={url}) failed, error: {err}") from err
