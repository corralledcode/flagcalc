PTH=${PTH:-'../bin'}

$PTH/flagcalc -r 128 p=0.5 10 -a z=CUDAomegat -v i=minimal3.cfg

$PTH/flagcalc -r 32 p=0.5 10 -a p=CUDAmetricsp -v i=minimal3.cfg set allsets

$PTH/flagcalc -r 8 p=0.5 10 -a p=CUDAmetricsp -a p="<<radiusm,diamm,circm>>" -v i=minimal3.cfg set allsets rt vrunt