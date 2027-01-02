//
// Created by peter on 2026-12-31.
//

#include "valms.h"
#include "setitr/setitr.h"



// valms::~valms() = default;

valms::valms(const valms& other)
    : t(other.t), v(other.v),
      seti(other.seti && (other.t == mtset || other.t == mttuple) ? other.seti->clone() : nullptr), // or nullptr if seti shouldn't be cloned
      uv(other.uv),
      owns_ptrs(other.owns_ptrs)  {};

valms& valms::operator=(const valms& other)
{
    if (this != &other) {
        t = other.t;
        v = other.v;
        seti = other.seti && (other.t == mtset || other.t == mttuple) ? other.seti->clone() : nullptr; // or nullptr
        uv = other.uv;
        owns_ptrs = other.owns_ptrs;
    }
    return *this;
}

valms::valms(valms&&) noexcept = default;
valms& valms::operator=(valms&&) noexcept = default;




void valms::clear() noexcept
{
    switch (t) {
        case mtset:
        case mttuple:
            if (owns_ptrs && seti)
            {
                delete seti;
                seti = nullptr;
            }
            break;
    case mtstring:
        if (owns_ptrs && v.rv)
        {
            delete v.rv;
            v.rv = nullptr;
        }
            break;
    case mtgraph:
            // if (owns_ptrs && v.nsv)
            // {
                // delete v.nsv;
                // v.nsv = nullptr;
            // }
            break;
    case mtuncast:
        if (owns_ptrs && uv)
        {
            delete uv;
            uv = nullptr;
        }
            break;
        default:
            break;
    }
}



valms::~valms()
{
    clear();
}
/*
valms::valms(const valms& other)
    : t(other.t), v(other.v), seti(nullptr), uv(nullptr)
{
    switch (t) {
        case mtset:
        case mttuple:
            seti = other.seti; // ? other.seti->clone() : nullptr;
            break;
        case mtstring:
            v.rv = other.v.rv ? new std::string(*other.v.rv) : nullptr;
            break;
        case mtgraph:
            // Clone graph/neighbors if valms owns them, or copy pointer if shared
            v.nsv = other.v.nsv;
            break;
        case mtuncast:
            uv = other.uv ? new valms(*other.uv) : nullptr;
            break;
        default:
            break;
    }
}

valms& valms::operator=(const valms& other)
{
    if (this != &other) {
        clear();
        t = other.t;
        v = other.v;
        seti = nullptr;
        uv = nullptr;

        switch (t) {
            case mtset:
            case mttuple:
                seti = other.seti; // ? other.seti->clone() : nullptr;
                break;
            case mtstring:
                v.rv = other.v.rv ? new std::string(*other.v.rv) : nullptr;
                break;
            case mtgraph:
                v.nsv = other.v.nsv;
                break;
            case mtuncast:
                uv = other.uv ? new valms(*other.uv) : nullptr;
                break;
            default:
                break;
        }
    }
    return *this;
}

valms::valms(valms&& other) noexcept
    : t(other.t), v(other.v), seti(other.seti), uv(other.uv)
{
    // Critical: null out source pointers so `other.~valms()` does NOT double-free!
    other.seti = nullptr;
    other.uv = nullptr;
    other.v = vals{};
    other.t = mtbool;
}

valms& valms::operator=(valms&& other) noexcept
{
    if (this != &other) {
        clear();
        t = other.t;
        v = other.v;
        seti = other.seti;
        uv = other.uv;

        other.seti = nullptr;
        other.uv = nullptr;
        other.v = vals{};
        other.t = mtbool;
    }
    return *this;
}

*/