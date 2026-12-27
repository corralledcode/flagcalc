//
// Created by peterglenn on 7/15/24.
//

#ifndef MATHFN_H
#define MATHFN_H

#include <vector>
#include <map>
#include <string>

#include "types/graphs.h"

#pragma once


AUTCOUNT_t nchoosek( const VERTEX_t n, const VERTEX_t k);
AUTCOUNT_t stirling(VERTEX_t n, VERTEX_t k);

AUTCOUNT_t bellNumber(uint8_t n);

double isinffn( std::vector<double>& din );

double floorfn( std::vector<double>& din );

double ceilfn( std::vector<double>& din );

double logfn( std::vector<double>& din );
double log10fn( std::vector<double>& din );
double log2fn( std::vector<double>& din );
double logbfn( std::vector<double>& din );

double sinfn( std::vector<double>& din);

double cosfn( std::vector<double>& din);

double tanfn( std::vector<double>& din);

double gammafn( std::vector<double>& din);
double nchoosekfn( std::vector<double>& din );

double expfn(std::vector<double>& din);

double absfn(std::vector<double>& din);

double modfn(std::vector<double>& din);

double stirlingfn(std::vector<double>& din);

double bellfn(std::vector<double>& din);

double sqrtfn( std::vector<double>& din);

double phifn( std::vector<double>& din);

double asinfn( std::vector<double>& din);
double acosfn( std::vector<double>& din);
double atanfn( std::vector<double>& din);
double atan2fn( std::vector<double>& din);
double pifn( std::vector<double>& din);

inline std::map<std::string,std::pair<double (*)(std::vector<double>&),uint8_t>> global_fnptrs
    {{"log", {&logfn,1}},
     {"log10",{&log10fn,1}},
     {"log2",{&log2fn,1}},
     {"logb",{&logbfn,2}},
     {"sin", {&sinfn,1}},
     {"cos", {&cosfn,1}},
     {"tan", {&tanfn,1}},
     {"floor", {&floorfn,1}},
     {"ceil", {&ceilfn,1}},
     {"gamma", {&gammafn,1}},
     {"nchoosek", {&nchoosekfn,2}},
     {"exp",{&expfn,1}},
     {"isinf",{&isinffn,1}},
     {"abs",{&absfn,1}},
     {"mod",{&modfn,2}},
     {"stirling",{&stirlingfn,2}},
     {"bell",{&bellfn,1}},
     {"sqrt",{&sqrtfn,1}},
     {"phi",{&phifn,1}},
     {"asin",{&asinfn,1}},
     {"acos",{&acosfn,1}},
     {"atan",{&atanfn,1}},
     {"atan2",{&atan2fn,2}},
     {"pi",{&pifn,0}}};

#endif //MATHFN_H
