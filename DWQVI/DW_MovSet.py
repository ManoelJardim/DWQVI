# -*- coding: utf-8 -*-
"""
Created on Fri May 17 13:36:06 2024

@author: B2AY
"""
import time
start=time.time()
import cProfile
import numpy as np
import scipy as sc
import sys
import pandas as pd
from gams import *
from scipy.io import loadmat
#from scipy.optimize import minimize
from cvxopt import matrix, solvers

'''
Model options:'MovSet3A1','MovSet3A2','MovSet3B1','MovSet3B2'
'''
teta=0.5 #teta=1: Gradg(xM,xM), teta=0: Gradg(xM,y).
model='MovSet3A1'
#MovSet3A1 e B1: nVar=1000, A2 e B2: nVar=2000
nVar=1000

ws=GamsWorkspace()

import numpy as np

def generateA(n):
    lambda_A = np.zeros((n,1))
    for i in range(n):
        lambda_A[i] = np.sin(((i-1)/n)*np.pi/2)*10+1
    
    vec_A = np.zeros((n,1))
    for i in range(n):
        vec_A[i] = 9*np.cos(((i-1)/n)*2*np.pi)+1
    
    V_A = np.zeros((n,n))
    for i in range(n):
        V_A[:,i] = vec_A.flatten()
    
    for i in range(n):
        c = 1
        for j in range(i,n):
            V_A[i,j] = V_A[i,j] + c
            c = c + 1
    
    Q, R = np.linalg.qr(V_A)
    A=Q@np.diag(lambda_A.flatten())@np.transpose(Q)
    eigA=np.linalg.eig(A)[0]
    return A, eigA

def generateM(n, a, eigA):
    vec_M = np.zeros((n,1))
    for i in range(n):
        vec_M[i] = 9*np.cos(((i-1)/n)*np.pi)+1

    M = np.zeros((n,n))
    for i in range(n):
        M[:,i] = vec_M.flatten() + (i-1)
    
    M = M*a*min(eigA)/(max(eigA)*np.linalg.norm(M,2))
    return M

def generateQ(n):
    vec_Q = np.zeros((n,1))
    for i in range(n):
        vec_Q[i] = np.cos(((i-1)/n)*np.pi/2) + 0.1
    
    Q = np.diag(vec_Q.flatten())
    return Q

if  model=='MovSet3A1':
    [QVItestA,eigA] = generateA(1000)
    QVItestM = generateM(1000,.1,eigA)
    QVItestQ = generateQ(1000)

if  model=='MovSet3A2':
    [QVItestA,eigA] = generateA(2000)
    QVItestM = generateM(2000,.1,eigA)
    QVItestQ = generateQ(2000)

if  model=='MovSet3B1':
    [QVItestA,eigA] = generateA(1000)
    QVItestM = generateM(1000,2,eigA)
    QVItestQ = generateQ(1000)

if  model=='MovSet3B2':
    [QVItestA,eigA] = generateA(2000)
    QVItestM = generateM(2000,2,eigA)
    QVItestQ = generateQ(2000)
  
###############################################################################
A=QVItestA
M=QVItestM
Q=QVItestQ
b=10*np.ones((nVar,1))
d=nVar
M1=Q
M2=Q@M
M3=np.transpose(M)@Q
M4=np.transpose(M)@Q@M
Adf=pd.DataFrame(A)
M1df=pd.DataFrame(M1+0.000000001)
M2df=pd.DataFrame(M2+0.000000001)
M3df=pd.DataFrame(M3+0.000000001)
M4df=pd.DataFrame(M4+0.000000001)
############################GAMS direto
output_file = "output_table_direto"

header_text = """\
set n / 0*"""+str(nVar-1)+""" /; 
alias(n,i);
alias(n,l);\n
"""
delim=','
with open(output_file, "w") as file:
    file.write(header_text)
    file.write("table A(i,n)\n")
    file.write('$onDelim\n')
    col_labels = list(map(str, Adf.columns))
    file.write(delim + delim.join(col_labels) + '\n')
    for row_label, row in zip(Adf.index, Adf.itertuples(index=False)):
        file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
    file.write('$offDelim')
    file.write("\n;\n\n")
    
    file.write("table M1(i,n)\n")
    file.write('$onDelim\n')
    col_labels = list(map(str, M1df.columns))
    file.write(delim + delim.join(col_labels) + '\n')
    for row_label, row in zip(M1df.index, M1df.itertuples(index=False)):
        file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
    file.write('$offDelim')
    file.write("\n;\n\n")
    
    file.write("table M2(i,n)\n")
    file.write('$onDelim\n')
    col_labels = list(map(str, M2df.columns))
    file.write(delim + delim.join(col_labels) + '\n')
    for row_label, row in zip(M2df.index, M2df.itertuples(index=False)):
        file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
    file.write('$offDelim')
    file.write("\n;\n\n")
    
    file.write("table M3(i,n)\n")
    file.write('$onDelim\n')
    col_labels = list(map(str, M3df.columns))
    file.write(delim + delim.join(col_labels) + '\n')
    for row_label, row in zip(M3df.index, M3df.itertuples(index=False)):
        file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
    file.write('$offDelim')
    file.write("\n;\n\n")
    
    file.write("table M4(i,n)\n")
    file.write('$onDelim\n')
    col_labels = list(map(str, M4df.columns))
    file.write(delim + delim.join(col_labels) + '\n')
    for row_label, row in zip(M4df.index, M4df.itertuples(index=False)):
        file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
    file.write('$offDelim')
    file.write("\n;\n\n")
        
    file.write("parameters\nd/ """+str(d))
    file.write("/;\n")
    
    num_rows = b.shape[0]
    file.write("parameters\nb(i)/")
    values = [f"{row} {b[row, 0]}" for row in range(num_rows)]
    file.write(", ".join(values))
    file.write("/;\n")
    
    
    file.write("variables\n")
    file.write("  y(n)  'variable of interest, aka decision variable'\n")
    file.write("  x(n)  'parameter variable shadowing y'\n")
    file.write("  ;\n")
    file.write("equations\n")
    file.write("  F(i)   'FOC for agent optimization models'\n")
    file.write("  g   'define feasible set K(tx) for QVI'\n")
    file.write(";\n")
    file.write("F(i)..  sum{n, A(i,n)*y(n)} + b(i) =N= 0;\n\n")
    file.write("g..  sum{l,y(l)*(sum{n, M1(l,n)*y(n)})} -sum{l,y(l)*(sum{n, M2(l,n)*x(n)})} -sum{l,x(l)*(sum{n, M3(l,n)*y(n)})} +sum{l,x(l)*(sum{n, M4(l,n)*x(n)})}=L= d;\n")
    file.write("model m / F, g /;\n")
    file.write("file annotations / '%emp.info%' /;\n")
    file.write("putclose annotations  'qvi  F y x g'  ;\n")
    file.write("solve m using emp;")

job1=ws.add_job_from_file()
print('comecou QVI')
t0=time.time()
job1.run()
Tdireto=time.time()-t0
print('terminou QVI')
v = job1.out_db["x"]
xd=[]
for rec in v:
    xd.append(rec.level)
xd=np.array(xd).reshape(nVar,1)

def F(y):
    F=A@y+b
    return F

def g(x,y):
    g=np.transpose(y-M@x)@Q@(y-M@x)-d
    return g

delim=','

def VI_sub(lam,xM,teta):
    if teta==1:
        bnovo=matrix(b+2*lam*Q@(np.eye(nVar)-M)@xM)
        Anovo=matrix(A)
    else:
        bnovo=matrix(b-2*lam*Q@M@xM)
        Anovo=matrix(A+2*lam*Q)
    
    G = matrix(np.vstack((-np.eye(nVar),np.eye(nVar))))
    h = matrix(np.vstack((10*np.ones((nVar,1)),10*np.ones((nVar,1)))))
    
    solT=solvers.qp(Anovo, bnovo, G, h)
    solT = np.array(solT['x'])

def VI_lin(lam,xM,teta):        
    bnovo=b-(1-teta)*lam*2*Q@M@xM+teta*lam*2*Q@(xM-M@xM)
    Anovo=A+(1-teta)*lam*2*Q
    solT=np.linalg.solve(Anovo,-bnovo)
    return solT

tole=-0.0001
k=2

ts0=time.time()


x0=0*np.ones((nVar,1))
lam0=0

Tdw=0
t1=time.time()
x1=VI_lin(lam0,x0,teta)
Tdw=Tdw+time.time()-t1
Xs=np.hstack((x0,x1))


GAP=-1

tc=0

while (GAP<tole)and(k<=500):
    Ait=np.transpose(Xs)@A@Xs+0.000000001
    bit=np.transpose(Xs)@b
    
    M1it=np.transpose(Xs)@M1@Xs+0.000000001
    M2it=np.transpose(Xs)@M2@Xs+0.000000001
    M3it=np.transpose(Xs)@M3@Xs+0.000000001
    M4it=np.transpose(Xs)@M4@Xs+0.000000001
    
    Adf=pd.DataFrame(Ait)
    M1df=pd.DataFrame(M1it)
    M2df=pd.DataFrame(M2it)
    M3df=pd.DataFrame(M3it)
    M4df=pd.DataFrame(M4it)
    
    ########################################################
    output_file = "output_table.gms"
    
    header_text = """\
set k / 0*"""+str(k-1)+""" /; 
set u / 0*1 /; 
alias(k,i);
alias(k,l);\n
"""
    delim=','
    with open(output_file, "w") as file:
        file.write(header_text)
        file.write("table A(i,k)\n")
        file.write('$onDelim\n')
        col_labels = list(map(str, Adf.columns))
        file.write(delim + delim.join(col_labels) + '\n')
        for row_label, row in zip(Adf.index, Adf.itertuples(index=False)):
            file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
        file.write('$offDelim')
        file.write("\n;\n\n")
        
        file.write("table M1(i,k)\n")
        file.write('$onDelim\n')
        col_labels = list(map(str, M1df.columns))
        file.write(delim + delim.join(col_labels) + '\n')
        for row_label, row in zip(M1df.index, M1df.itertuples(index=False)):
            file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
        file.write('$offDelim')
        file.write("\n;\n\n")
        
        file.write("table M2(i,k)\n")
        file.write('$onDelim\n')
        col_labels = list(map(str, M2df.columns))
        file.write(delim + delim.join(col_labels) + '\n')
        for row_label, row in zip(M2df.index, M2df.itertuples(index=False)):
            file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
        file.write('$offDelim')
        file.write("\n;\n\n")
        
        file.write("table M3(i,k)\n")
        file.write('$onDelim\n')
        col_labels = list(map(str, M3df.columns))
        file.write(delim + delim.join(col_labels) + '\n')
        for row_label, row in zip(M3df.index, M3df.itertuples(index=False)):
            file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
        file.write('$offDelim')
        file.write("\n;\n\n")
        
        file.write("table M4(i,k)\n")
        file.write('$onDelim\n')
        col_labels = list(map(str, M4df.columns))
        file.write(delim + delim.join(col_labels) + '\n')
        for row_label, row in zip(M4df.index, M4df.itertuples(index=False)):
            file.write(str(row_label) + delim + delim.join(map(str, row)) + '\n')
        file.write('$offDelim')
        file.write("\n;\n\n")
            
        file.write("parameters\nd/ """+str(d))
        file.write("/;\n")
        num_rows = bit.shape[0]
        file.write("parameters\nb(i)/")
        values = [f"{row} {bit[row, 0]}" for row in range(num_rows)]
        file.write(", ".join(values))
        file.write("/;\n")
        
        file.write("positive variables\n")
        file.write("  ty(k)  'variable of interest, aka decision variable'\n")
        file.write("  tx(k)  'parameter variable shadowing y'\n")
        file.write("  ;\n")
        file.write("ty.up(k) = 1;  tx.up(k) = 1;\n")
        file.write("equations\n")
        file.write("  F(i)   'FOC for agent optimization models'\n")
        file.write("  g   'define feasible set K(tx) for QVI'\n")
        file.write("  h   'define feasible set K(tx) for QVI'\n") ##################OBS
        file.write(";\n")
        file.write("F(i)..  sum{k, A(i,k)*ty(k)} + b(i) =N= 0;\n\n")
        file.write("g..  sum{l,ty(l)*(sum{k, M1(l,k)*ty(k)})} -sum{l,ty(l)*(sum{k, M2(l,k)*tx(k)})} -sum{l,tx(l)*(sum{k, M3(l,k)*ty(k)})} +sum{l,tx(l)*(sum{k, M4(l,k)*tx(k)})}=L= d;\n")
        file.write("h..  sum{l,ty(l)} =E= 1;\n")
        file.write("model m / F, h, g /;\n")
        file.write("file annotations / '%emp.info%' /;\n")
        file.write("putclose annotations  'qvi  F ty tx h g'  ;\n")
        file.write("solve m using emp;")
    job0=ws.add_job_from_file()
    t1=time.time()
    job0.run()
    Tdw=Tdw+time.time()-t1
    v = job0.out_db["tx"]
    t=[]
    for rec in v:
        t.append(rec.level)
    t=np.array(t).reshape(k,1)
    mult = job0.out_db["g"]
    lam=[]
    for rec in mult:
        lam.append(rec.marginal)
    lam=np.array(lam).reshape(1,1)
    xM=Xs@t
    lam=-lam
    t1=time.time()
    xs=VI_lin(lam,xM,teta)
    Tdw=Tdw+time.time()-t1
    Xs=np.hstack((Xs,xs))
    k+=1 
    parc=2*lam*Q@(np.eye(nVar)-M)@xM
    GAP=np.transpose(F(xM)+parc)@(xs-xM)
    print('GAP=',GAP[0,0])
Tdw=time.time()-ts0
print('\n Iterações= ',k-1)
print('Tempo DW: ',Tdw)    
print('\n Tempo Direto= ',Tdireto)

