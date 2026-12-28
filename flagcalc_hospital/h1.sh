PTH=${PTH:-'../bin'}

$PTH/flagcalc -r 100 p=0.5 24

# $PTH/flagcalc -r 25 p=0.5 1 -a s="EXISTS (k IN dimm, kconnc(k) AND NOT kconnc(k+1))"

# $PTH/flagcalc -r 25 p=0.15 100000 -a s="kconnc(1) IFF conn1c" s=conn1c


# $PTH/flagcalc -r 15 p=0.5 100 -a a="MIN (k IN dimm, kconnc(k+1) AND NOT kconnc(k+2), k+1)"

# $PTH/flagcalc -r 50 p=0.5 1000 -a s="st(BIGCUPD (v IN V, SETD(u IN V,u < v AND ac(u,v), {u,v}))) == edgecm" -v set allsets i=minimal3.cfg

# $PTH/flagcalc -r 75 p=0.5 10000 -a s="st(BIGCUPD (v IN V, SETD(u IN V,u < v AND ac(u,v), {u,v}))) == edgecm" -v set allsets i=minimal3.cfg

# $PTH/flagcalc -r 24 p=0.5 1 -a e="BIGCUPD (s IN Ps(V), s)" -v i=minimal3.cfg
# $PTH/flagcalc -r 24 p=0.5 1 -a e="BIGCUPD (s IN Ps(V), s)" -v i=minimal3.cfg

# $PTH/flagcalc -r 12 p=0.5 1 -a e="BIGCUP (s IN Ps(V), t IN Ps(V), s CUP t)" -v rt crit graphs graph
# $PTH/flagcalc -r 14 p=0.5 1 -a z="st(BIGCUP (s IN Ps(V), t IN Ps(V), s CUP t))" -v rt crit graphs graph

# $PTH/flagcalc -r 256 p=0.5 10000 -a a="BIGCUPD (e IN E, e)" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 256 p=0.5 10000 -a a="BIGCUP (e IN E, e) CAP BIGCUP (e IN E, e)" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 256 p=0.5 10000 -a a="BIGCUP (e IN E, e)" -v rt crit i=minimal3.cfg


# $PTH/flagcalc -r 8 p=0.5 100 -a a="BIGCUP (S IN Ps(E), S)" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 16 p=0.5 100 -a a="BIGCUP (S IN Ps(V), S) CAP BIGCUP (T IN Ps(V), T)" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 128 p=0.4 100 -a z="st(SETD (s IN E, s) CAP SETD (t IN E, t))" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 1024 p=0.5 100 -a z="st(SET (v IN V, v%2==0,v) CAP SET (v IN V, v%3 == 0, v))" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 128 p=0.4 100 -a z="st(SETD (s IN E, s) CAP SETD (s IN E, s))" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 256 p=0.4 100 -a e="SET (s IN E, s)" -v rt crit i=minimal3.cfg set allsets

# $PTH/flagcalc -r 5000 p=0.4 1000 -a e="SET (s IN V, s) CAP SET (s IN V, s)" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 128 p=0.4 1000 -a e="SET (s IN E, s) CAP SET (s IN E, s)" -v rt crit i=minimal3.cfg
# $PTH/flagcalc -r 256 p=0.4 1000 -a e="E" -v rt crit i=minimal3.cfg vrunt

# $PTH/flagcalc -r 24 p=0.5 100 -a z=Chit -v rt crit vrunt i=minimal3.cfg

# $PTH/flagcalc -r 24 p=0.5 100 -a a=Chit -v rt crit vrunt i=minimal3.cfg

# $PTH/flagcalc -r 48 p=0.5 50 -a a=Chigreedyt -a a=Chit -a z="Chigreedyt - Chit" -v rt crit i=minimal3.cfg

$PTH/flagcalc -r 96 p=0.5 128 -a a="st(E CAP SET (e IN E, st(e) == 2, e CUP {}))" -v rt crit i=minimal3.cfg

# $PTH/flagcalc -r 128 p=0.5 128 -a a="st(SET (e IN E, st(e) == 2, e CUP {}))" -v rt crit i=minimal3.cfg
# $PTH/flagcalc -r 128 p=0.5 1 -a "a=SETD (e IN E, st(e) == 2, e CUP {}) CAP E" -v rt crit i=minimal3.cfg
# $PTH/flagcalc -r 256 p=0.5 128 -a "e=SETD (e IN E, st(e) == 2, e) CAP SETD (e IN E, st(e) == 2, e)" -v rt crit i=minimal3.cfg