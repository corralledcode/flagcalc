PTH=${PTH:-'../bin'}

$PTH/flagcalc -d testgraph/Paley/Paleygraph5.fcg -r 5 p=0.5 100000 -a isp=Ramsey.dat s1="NOT cliqueorindependentset(3)" s2="FORALL (d IN BIN(\"d0\"), embedsc(d))" -v i=minimal3.cfg
$PTH/flagcalc -r 8 p=0.5 100000 -a isp=Ramsey.dat s="counterRamsey(3,4)" -f passed -v  rt fp Fp fpnone

# Should be all three unique
$PTH/flagcalc -d f="-abcdefgha ae bf" f="-abcdefgha ad bf cg" f="-abcdefgha ae bf cg dh" -a isp=Ramsey.dat s="counterRamsey(3,4)" -f passed -v  rt fp Fp fpnone

$PTH/flagcalc -r 8 p=0.5 100000 -a isp=Ramsey.dat s="counterRamsey(3,4)" -f passed -v  rt fp Fp fpnone