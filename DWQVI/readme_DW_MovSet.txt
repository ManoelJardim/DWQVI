For DW_MovSet.py

------------------------------------------------------------------------------------------

Choose the teta value for VI subproblems: if teta=1, we have the relaxation using Gradg(xM,xM); if teta=0, we have the relaxation using Gradg(xM,y), teta between 0 and 1 is a convex combination of them.

--------------------------------------------------------------------------------------------

Choose your model from the options: 'MovSet3A1', 'MovSet3A2', 'MovSet3B1', 'MovSet3B2'.

model='MovSet3A1'

---------------------------------------------------------------------------------------------

Set nVar=1000 if you choose 'MovSet3A1' or 'MovSet3B1'.

Set nVar=2000 in the other case.

--------------------------------------------------------------------------------------------
Enter the directory of your GAMS software in:

ws=GamsWorkspace(system_directory="HERE")

----------------------------------------------------------------------------------------------

Enter the directory where you will create and run the output_table_direto.gms and output_table.gms files:

job0=ws.add_job_from_file("HERE/output_table_direto.gms")

job1=ws.add_job_from_file("HERE/output_table.gms")

------------------------------------------------------------------------------------------------

output_table_direto.gms is a file created to run in GAMS, solving the problem directly using EMP.

output_table.gms is the file with Master-QVI created to run in GAMS in each iteration of the Dantzig-Wolfe method.

------------------------------------------------------------------------------------------------