#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import numpy as np

def load(path):

    with open(path, 'r') as f:
        data = json.load(f)
    
    return data


def save(data, path):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, 
                  skipkeys=True, indent=4, separators=(", ", ": "))


def Print(data):

    print(json.dumps(data, skipkeys=True, indent=4, separators=(", ", ": ")))

def nan():
    pass

def read(param, key, default=nan, dtype=None, ifprint=False):
    if default is nan:
        assert key in param
        out = param[key]
    else:
        if key in param:
            out = param[key]
        else:
            out = default
    if dtype != None:
        assert isinstance(out, dtype)
    if ifprint:
        if not isinstance(out, str):
            p_out = str(out).replace(',', ',\n'+33*' ')
        else:
            p_out = out
        print(f"{str(key):<30}   {p_out}")
    return out

