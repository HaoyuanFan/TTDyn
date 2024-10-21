
# import os
# import sys
import json

"""
    class: Parameters
    
    created by Hao at Dec 19, 2023
"""

"""
    Revisement Content & Date
    
    1. (2023/12/21) add parameters.show() function for printing the parameters.
    
    2. (2024/03/13) add __call__ to provide a new way to get parameters
"""


# store the parameters
class parameters(object):
    
    def __init__(self, data_=None):
        
        if data_ != None:
            if type(data_) == dict:
                self.data = data_
            else:
                raise TypeError("<parameters> should be initialized with <dir>!")
        else:
            self.data = {}

    def __call__(self, key):
        if key in self.data.keys():
            return self.data[key]
        else:
            raise ValueError("parameter \'{}\' doesn't exist".format(key))

    def __getattr__(self, item):
        
        return self.data[item]
    
    def add(self, item, value):
        
        self.data[item] = value
        
        return None
    
    def save_json(self, path):
        
        f = open(path, 'w')
        f.write(json.dumps(self.data, indent=4))
        f.close()
        
        return None
    
    def show(self, seperator="=", seperator_length=50, key_width="max", index=True):
        
        seperators = seperator_length * seperator
        print('\n'+seperators)
        
        if key_width == "max":
            key_width = max(list(map(len, self.data.keys())))
        print_str = "{:%ds}: {}"%key_width
        index_width = len(str(len(self.data.keys())))
        index_str = "({:%ds})"%index_width
        i = 0
        for key in self.data.keys():
            if index:
                i += 1
                print(index_str.format(str(i).center(index_width)), end=' ')
            print(print_str.format(key, self.data[key]))
        print(seperators+'\n')
        
        return None


def load_json(path): # not for object
        
    f = open(path, 'r')
    d = json.load(f)
    f.close()
        
    return parameters(d)
    
