//
// Created by peterglenn on 6/12/24.
//

#ifndef FEATURE_H
#define FEATURE_H

#pragma once
#include <filesystem>

#include "../config.h"

// #include "config.h"


// #ifdef FLAGCALC_CUDA
// #include "cudameas.cu"
// #endif

#include <chrono>
#include <iostream>
#include <string>
#include <fstream>
#include <wchar.h>

#include "../asymp.h"
#include "../graphio.h"
#include "../graphoutcome.h"
#include "../types/graphs.h"
#include "../prob.h"
#include "../workspace.h"
#include "../mantel.h"
#include "../thread_pool.cpp"
#include "../evaluate/eval_records.h"
// #include "cudaengine.cuh"
#include "../meas.cpp"
#include "../centralFactory.cpp"
#include "../measures/builtinFactory.h"
#include <variant>

#include <map>
#include <string>
#include <nlohmann/json.hpp>

#ifdef FLAGCALCWITHPYTHON
// below all included in ameas.h
// #include <pybind11/embed.h>
// #include <pybind11/stl.h>
// #include <pybind11/pybind11.h>
// namespace py = pybind11;
#endif

#include "../probsub.cpp"
#include "../evaluate/eval_formulaclass.h"
#include "../measures/meas_nonsets.h"
#include "../measures/meas_sentential.h"

//default is to enumisomorphisms
#define DEFAULTCMDLINESWITCH "i"

//Choose ONE of the two following
//#define NAIVESORT
#define QUICKSORT

//Choose ONE of the two following
#define THREADPOOL4
//#define NOTTHREADED4

// Leave this ON
#define THREADPOOL5

//#define THREADED7

#define THREADCHECKCRITERION

#define COMMENTSTARTDELIMITER "/*"
#define COMMENTENDDELIMITER "*/"
#define COMMENTENTIRELINEDELIMITER "////"
// please don't use entire line delimiter for comments until rewriting readfromfile to include newlines;
// as it stands, using the entirelinedelimiter comments until the END line is reached

#define QUICKSORTTHREADED_THRESHOLD 10000

// should be defined in CMakeLists.txt
#ifndef APP_NAME
#define APP_NAME "flagcalc"
#endif

#ifndef UMBRELLA_NAME
#define UMBRELLA_NAME "flagcalc"
#endif

class configfeature;
inline configfeature* globalcfg;

class feature {
protected:
    std::istream* _is;
    std::ostream* _os;
    workspace* _ws;

    void openfcgfileandobtaingraphs(std::ifstream& ifs, std::vector<WORKSPACEINDEX_t>* totake, workspace* newws, bool takeall);
public:
    binclass lastbin;
    unsigned thread_count = std::thread::hardware_concurrency();
    virtual void setthread_count (const unsigned thread_countin) {
        thread_count = thread_countin;
    }
    virtual std::string cmdlineoption() {return "";};
    virtual std::string cmdlineoptionlong() { return "";};
    virtual void listoptions() {
        *_os << "Options for command line \"-" << cmdlineoption() << "\": " << cmdlineoptionlong() << "\n";
    }
    virtual void execute(const std::vector<std::string>&);
    feature( std::istream* is, std::ostream* os, workspace* ws ) {
        _is = is;
        _os = os;
        _ws = ws;
    }
    virtual ~feature() = default;
};

inline void feature::openfcgfileandobtaingraphs(std::ifstream& ifs, std::vector<WORKSPACEINDEX_t>* totake, workspace* newws, bool takeall)
{
    std::istream* is = &ifs;
    std::ostream* os = _os;

    // unsigned const thread_count = std::thread::hardware_concurrency();
    std::vector<std::future<bool>> t;
    t.resize(thread_count);

    std::vector<std::vector<std::string>> items {};
    items.resize(thread_count);

    std::string item {};
    int delimetercount = 0;

    std::vector<bool> res {};
    res.resize(thread_count);

    std::vector<graphitem*> giv {};
    giv.resize(thread_count);

    std::vector<bool> foundname {};
    foundname.resize(thread_count);

    std::vector<std::string> name {};
    name.resize(thread_count);

    THREADINDEX_t threadidx = 0;
    WORKSPACEINDEX_t n = 0;
    WORKSPACEINDEX_t m = 0;
    bool done = false;
    while (!done && (takeall || m < totake->size())) {
        delimetercount = 0;

        threadidx = 0;
        while ((threadidx < thread_count) && !done && (takeall || m < (*totake).size())) {
            foundname[threadidx] = false;
            done = !(*is >> item);

            while (!done) {
                if (item == "END" || item == "###") {
                    if( ++delimetercount >= 2 ) {
                        delimetercount = 0;
                        done = done || (is == &std::cin);
                        ++n;
                        break;
                    }
                } else
                    if (takeall || (*totake)[m] == n)
                        items[threadidx].push_back(item);
                if (takeall || (*totake)[m] == n)
                    if (!foundname[threadidx])
                        if (int pos = item.find("#name=") != std::string::npos) {
                            foundname[threadidx] = true;
                            std::string initial = item.substr(pos+5,item.size()-pos-5);
                            if (int pos2 = initial.find(" ") != std::string::npos) {
                                name[threadidx] =  item.substr(pos+5,pos2);
                            } else
                                name[threadidx] = item.substr(pos+5,item.size()-pos-5);
                        }

                done = !(*is >> item);
            }
            if (takeall || (n > 0 && (*totake)[m] == n-1))
            {
                giv[threadidx] = new graphitem();
                if (foundname[threadidx])
                    giv[threadidx]->name = name[threadidx];
                t[threadidx] = std::async(&graphitem::isitemstr,giv[threadidx],items[threadidx]);
                ++threadidx;
                ++m;
            }
        }
        for (THREADINDEX_t r = 0; r < threadidx; ++r) {
            res[r] = t[r].get();
            items[r].clear();
            items[r].resize(0);
        }

        for (THREADINDEX_t r = 0; r < threadidx; ++r) {
            if (res[r]) {
                if (giv[r]->name == "") {
                    giv[r]->name = newws->getuniquename(giv[r]->classname);
                }
                giv[r]->bin = lastbin;
                newws->items.push_back(giv[r]);
            } else
                delete giv[r];
        }
    }
}

// in addition to feature->thread_count, some quantifiermanager in particular, need thread_count
inline unsigned global_thread_count = std::thread::hardware_concurrency();






#endif //FEATURE_H
