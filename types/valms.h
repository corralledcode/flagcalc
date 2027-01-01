//
// Created by peter on 2026-12-31.
//

#ifndef FLAGCALC_VALMS_H
#define FLAGCALC_VALMS_H
#include "graphs.h"
#include "types.h"


struct intpair
{
    int i;
    int j;
};

struct valspair;
union vals
{
    BOOL_t bv;
    double dv;
    LONGINT iv;
    neighborstype* nsv; // which has g built in
    std::string* rv;
};

struct valms
{

    measuretype t = mtbool;
    vals v{};
    SETITR_ptr seti = nullptr;
    valms* uv = nullptr;
    bool owns_ptrs = true;

    valms() = default;
    ~valms();
    void clear() noexcept;

    valms(const valms& other);
    valms& operator=(const valms& other);

    valms(valms&&) noexcept;
    valms& operator=(valms&&) noexcept;
};



inline const valms TRUE_VALMS = [] {
    valms v{};
    v.t = mtbool;
    v.v.bv = true;
    return v;
}();

inline const valms FALSE_VALMS = [] {
    valms v{};
    v.t = mtbool;
    v.v.bv = false;
    return v;
}();


#endif //FLAGCALC_VALMS_H