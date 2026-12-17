PTH=${PTH:-'../bin'}

# Not fragile per se, but testing contractions: example from Diestel 6th edition p. 20
$PTH/flagcalc -d f="-abcdefa abg agf bcg cfg" -a gm="Contractiong({\"f\",\"g\",\"c\"})" -v measg crit rt vrunt

# Diestel Lemma 3.2.4
$PTH/flagcalc -r r1 12 p=0.5 10000 -a s1="kconnc(3)" s2="EXISTS (e IN E, kconnc(Contractiong(e),3))" -v i=minimal3.cfg

$PTH/flagcalc -r 8 p=0.5 100000 -a s1="kconnc(4)" s2="EXISTS (e IN E, kconnc(Contractiong(e),4))" -v i=minimal3.cfg

$PTH/flagcalc -d f="abcde" -a s1="kconnc(4)" s2="EXISTS (e IN E, kconnc(Contractiong(e),4))" -v i=minimal3.cfg
