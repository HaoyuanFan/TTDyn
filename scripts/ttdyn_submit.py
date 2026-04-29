#!/usr/bin/env python

"""
Created on 2025/02/28
Updated on 2025/04/14

@author: Hao Zeng
"""
import subprocess
import argparse
import shutil
import os

parser = argparse.ArgumentParser(description='Submit TTDyn jobs to NYU-SH HPC')
parser.add_argument('-j', '--jobname', help='jobname, default is the name of input file', type=str, default=None)
parser.add_argument('-p', '--part', help='specify the partition to submit, argon/parallel/serial/acc, default is argon', type=str, default='argon')
parser.add_argument('-w', '--node', help='specify the particular node to submit, default is None', type=str, default=None)
parser.add_argument('-c', '--constraint', help='specify the specific cpu model to submit, default is None', type=str, default=None)
parser.add_argument('-n', '--nprocs', help='specify the number of CPU cores, default is 14', nargs='?', default='14', const='14')
parser.add_argument('-m', '--mem', help='specify the size of memory for each job, default is 20, unit is GB', nargs='?', default='20', const='20')
parser.add_argument('-hpc', '--hpc', help='specify if the job is for old/new HPC, default is new', type=str, default='new')
parser.add_argument('-v', '--version', help='specify version of TTDyn 0.2.0/0.2.1/0.2.1dev/unstable, default is 0.2.1', type=str, default='0.2.1')
parser.add_argument('input_file', nargs='*', help='input the name of TTDyn input file (*.json)')
args = parser.parse_args()

def sh_script_gen(part, node, constraint, nprocs, mem, input_file, hpc, version, jobname=None):
    base_name = os.path.splitext(input_file)[0]
    if jobname is None:
        jobname = base_name
    script_name = base_name + '.sh'
    with open(script_name, 'w') as sh:
        sh.write('#!/bin/bash\n\n')
        sh.write('#SBATCH --job-name=' + 'TTDyn-' + jobname + '\n')
        sh.write('#SBATCH --output=' + base_name + '.%j.log' + '\n')
        #sh.write('#SBATCH --error=' + base_name + '.%j.e' + '\n')
        sh.write('#SBATCH -p ' + part + '\n')
        if node != None:
            sh.write('#SBATCH -w ' + node + '\n')
        if constraint != None:
            sh.write(f'#SBATCH --constraint={constraint}\n')
        if part == 'parallel':
            sh.write('#SBATCH --time=7-00:00:00\n')
        elif part == "acc":
            sh.write('#SBATCH --time=7-00:00:00\n')
        elif part == 'serial':
            sh.write('#SBATCH --time=10-00:00:00\n')
        elif part == 'debug':
            sh.write('#SBATCH --time=1-00:00:00\n')
        elif part == 'argon':
            sh.write('#SBATCH --qos=argon\n')
        sh.write('#SBATCH --nodes=1\n')
        sh.write(f'#SBATCH -c {nprocs}\n')
        sh.write(f'#SBATCH --mem={mem}GB' + '\n\n')
        if hpc == "old":
            sh.write('#SBATCH --exclude=argon[17-20]\n\n')  # these nodes cannot run QCDyn normally

        sh.write('echo \"Started on `date` \"\n\n')
        sh.write('module purge\n')
        if hpc == "old":
            sh.write('module use /gpfsnyu/xspace/sungroup/modules\n')
        elif hpc == "new":
            sh.write("module use /gpfsnyu/xspace/sungroup/mods\n")
        sh.write(f'module load TTDyn/{version}\n\n')
        sh.write('TTDyn ' + input_file + '\n\n')
        sh.write('echo \"Finished on `date` \"\n\n')
    return script_name

assert os.path.exists(args.input_file[0]), f"file \"{os.path.abspath(args.input_file[0])}\" doesn't exist"
script_name = sh_script_gen(part=args.part, node=args.node, constraint=args.constraint, 
                            nprocs=args.nprocs, mem=args.mem, input_file=args.input_file[0], 
                            hpc=args.hpc, version=args.version, jobname=args.jobname)
sub = "sbatch  " + script_name
subp = subprocess.Popen(sub, shell=True)
subp.wait()
    
