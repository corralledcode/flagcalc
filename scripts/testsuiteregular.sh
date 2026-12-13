PTH=${PTH:-'../bin'}

$PTH/flagcalc -d testregular.dat -a isp="regular.dat" s="stronglyregular" s="regular" all -v i=minimal3.cfg crit allcrit

$PTH/flagcalc -d testregular.dat -a isp="regular.dat" s="stronglyregularofparams(16,5,0,2)" all -v i=minimal3.cfg

$PTH/flagcalc -d testgraph/Paley/Paleygraph17.fcg -a isp="regular.dat" s="stronglyregularofparams(17,8,3,4)" all -v i=minimal3.cfg

$PTH/flagcalc -d testgraph/Paley/Paleygraph5.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(5,2,0,1)" a="Lovaszthetam" z="Chit" a="diamm" a="girthm" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph9.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(9,4,1,2)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph13.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(13,6,2,3)" a="Lovaszthetam" z="Chit" a="diamm" a="girthm" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph17.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(17,8,3,4)" a="Lovaszthetam" z="Chit" a="diamm" a="girthm" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph25.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(25,12,5,6)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph29.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(29,14,6,7)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph37.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(37,18,8,9)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph41.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(41,20,9,10)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph49.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(49,24,11,12)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph53.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph61.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph73.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph81.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph89.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph97.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph101.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph109.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph113.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph121.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph125.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph137.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph149.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph157.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph169.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
$PTH/flagcalc -d testgraph/Paley/Paleygraph173.fcg -a isp="regular.dat" z="edgecm" s="NAMING (n AS dimm, stronglyregularofparams(n,(n-1)/2,(n-5)/4, (n-1)/4))" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph181.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph193.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph197.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph229.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph233.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph241.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph257.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph269.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph277.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph281.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph293.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph313.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph317.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph337.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph349.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph353.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph373.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph389.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph397.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph401.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph409.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph421.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph433.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph449.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph457.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph461.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph509.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph521.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph541.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph557.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph569.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph577.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph593.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph601.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph613.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph617.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph625.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph641.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
#$PTH/flagcalc -d testgraph/Paley/Paleygraph653.fcg -a isp="regular.dat" z="edgecm" s="stronglyregularofparams(53,26,12,13)" all -v i=minimal3.cfg
