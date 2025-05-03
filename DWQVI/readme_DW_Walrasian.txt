For DW_Walrasian.py:

--------------------------------------------------------------------------------

Enter the directory of your GAMS software in:

ws=GamsWorkspace(system_directory="HERE")

--------------------------------------------------------------------------------

Set the number of random executions of the algorithms: nExp=

Set the number of consumers: C=

Set the number of goods: P=

--------------------------------------------------------------------------------

Enter the directory where you will create and run the files output_table_direto_wal.gms, output_table.gms, and output_table_VIP.gms

job0=ws.add_job_from_file("HERE/output_table_direto_wal.gms")

job1=ws.add_job_from_file("HERE/output_table.gms")

jobvip=ws.add_job_from_file("HERE/output_table_VIP.gms")

--------------------------------------------------------------------------------

output_table_direto_wal.gms is a file created to run in GAMS, solving the problem directly using EMP.

output_table.gms is the file with Master-QVI created to run in GAMS in each iteration of the Dantzig-Wolfe method.

output_table_VIP.gms is the file with VI-subproblem involving market and firm variables, created to run in GAMS in each iteration of the Dantzig-Wolfe method.

-----------------------------------------------------------------------------------