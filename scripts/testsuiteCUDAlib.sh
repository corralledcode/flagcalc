PTH=${PTH:-'../bin'}

$PTH/flagcalc -r 128 p=0.5 10 -a z=CUDAomegat -v i=minimal3.cfg

$PTH/flagcalc -r 32 p=0.5 10 -a p=CUDAmetricsp -v i=minimal3.cfg set allsets

$PTH/flagcalc -r 8 p=0.5 10 -a p=CUDAmetricsp -a p="<<radiusm,diamm,circm>>" -v i=minimal3.cfg set allsets rt vrunt
$PTH/flagcalc -d f="abcdefghij" -a p="CUDAallpairsshortestpathp" -v set allsets crit min rt

$PTH/flagcalc -r 16 p=0.25 100 -a s="conn1c" s2="CUDAallpairsshortestpathp == TUPLE (v IN V, TUPLE (u IN V, st(Pathp(u,v))-1))" -v set allsets crit min rt
$PTH/flagcalc -r 128 p=0.1 100 -a s="conn1c" p2="CUDAallpairsshortestpathp" -a s="conn1c" p2="TUPLE (v IN V, TUPLE (u IN V, st(Pathp(u,v))-1))" -v i=minimal3.cfg
$PTH/flagcalc -r 128 p=0.1 128 -a s="conn1c" s2="CUDAallpairsshortestpathp == TUPLE (v IN V, TUPLE (u IN V, st(Pathp(u,v))-1))" -v i=minimal3.cfg
$PTH/flagcalc -r 512 p=0.05 1 -a a="NAMING (apsp AS CUDAallpairsshortestpathp, SUM (u IN dimm, v IN dimm, apsp[u][v])/(dimm*dimm))" -v i=minimal3.cfg

$PTH/flagcalc -r 16 p=0.5 5000 -a a="NAMING (n AS 4, MAX (m IN 200, Knc(n,m), m))" -v i=minimal3.cfg set allsets
$PTH/flagcalc -r 16 p=0.5 10 -a p="TUPLE (n IN 7, << n+1, AVERAGE (G IN BIN(\"r0\"), MAX (m IN 200, Knc(G,n+1,m), m))>>)" once -v i=minimal3.cfg set allsets
$PTH/flagcalc -r 16 p=0.5 200 -a p="TUPLE (n IN 6, << n+1, THREADED AVERAGE (G IN BIN(\"r0\"),  MAX (m IN 200, Knc(G,n+1,m), m))>>)" once -v i=minimal3.cfg set allsets
$PTH/flagcalc -r 16 p=0.25 200 -a p="TUPLE (n IN 6, << n+1, THREADED AVERAGE (G IN BIN(\"r0\"),  MAX (m IN 100, Knc(G,n+1,m), m))>>)" once -v i=minimal3.cfg set allsets
$PTH/flagcalc -r 16 p=0.5 15 -a s="FORALL (n IN dimm, MAX (m IN 200, Knc(n+1,m), m) == CUDAncliquecountt(n+1))" -v i=minimal3.cfg set allsets

# note at p=0.5 well out of bounds of an integer
$PTH/flagcalc -r 1024 p=0.25 1 -a a="CUDAncliquecountt(8)" -v i=minimal3.cfg
$PTH/flagcalc -r 1024 p=0.5 1 -a a="CUDAncliquecountt(8)" -v i=minimal3.cfg

$PTH/flagcalc -r 256 p=0.5 1 -a s="NAMING (omega AS CUDAomegat, FORALL (n IN dimm, omega >= n+1 IFF CUDAncliquecountt(n+1) > 0))" -v i=minimal3.cfg
$PTH/flagcalc -r 24 p=0.5 1 -a s="FORALL (n IN dimm, Knc(n+1,1) IFF CUDAncliquecountt(n+1) > 0)" -v i=minimal3.cfg
$PTH/flagcalc -r 24 p=0.5 1 -a s="THREADED FORALL (n IN dimm, Knc(n+1,1) IFF CUDAncliquecountt(n+1) > 0)" -v i=minimal3.cfg