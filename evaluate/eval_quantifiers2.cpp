//
// Created by peter on 2027-01-01.
//


#include "eval_quantifiers_factory.h"
#include "eval_records.h"
#include "eval_formulaclass.h"

template <bool HasCriterion>
const valms* eval_sum_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    res.v.dv = 0;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        double out;
        mtconverttocontinuous(*v,out);
        res.v.dv += out;
        qm.multipleadvance();
    }
    return &res;
}

template <bool HasCriterion>
const valms* eval_product_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    res.v.dv = 1;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        double out;
        mtconverttocontinuous(*v,out);
        res.v.dv *= out;
        qm.multipleadvance();
    }
    return &res;
}

template <bool HasCriterion>
const valms* eval_min_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    double min = std::numeric_limits<double>::infinity();
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        mtconverttocontinuous(*v,res.v.dv);
        if (min == std::numeric_limits<double>::infinity() || min == -std::numeric_limits<double>::infinity())
            min = res.v.dv;
        else
            min = res.v.dv < min ? res.v.dv : min;
        qm.multipleadvance();
    }
    res.v.dv = min;
    return &res;
}

template <bool HasCriterion>
const valms* eval_max_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    double max = -std::numeric_limits<double>::infinity();
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        double out;
        mtconverttocontinuous(*v,res.v.dv);
        if (max == -std::numeric_limits<double>::infinity() || max == std::numeric_limits<double>::infinity())
            max = res.v.dv;
        else
            max = res.v.dv > max ? res.v.dv : max;
        qm.multipleadvance();
    }
    res.v.dv = max;
    return &res;
}

template <bool HasCriterion>
const valms* eval_range_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    double max = -std::numeric_limits<double>::infinity();
    double min = std::numeric_limits<double>::infinity();
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        double out;
        mtconverttocontinuous(*v,res.v.dv);
        if (max == -std::numeric_limits<double>::infinity() || max == std::numeric_limits<double>::infinity())
            max = res.v.dv;
        else
            max = res.v.dv < max ? res.v.dv : max;
        if (min == std::numeric_limits<double>::infinity() || min == -std::numeric_limits<double>::infinity())
            min = res.v.dv;
        else
            min = res.v.dv < min ? res.v.dv : min;
        qm.multipleadvance();
    }
    res.v.dv = max - min;
    return &res;
}

template <bool HasCriterion>
const valms* eval_average_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtcontinuous);
    res.v.dv = 0;
    size_t count = 0;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        ++count;
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        double out;
        mtconverttocontinuous(*v,out);
        res.v.dv += out;
        qm.multipleadvance();
    }
    res.v.dv = count > 0 ? res.v.dv / count : 0;
    return &res;
}

template <bool HasCriterion>
const valms* eval_tally_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtdiscrete);
    res.v.iv = 0;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        LONGINT tmp;
        mtconverttodiscrete(*v,tmp);
        res.v.iv += tmp;
        qm.multipleadvance();
    }
    return &res;
}

template <bool HasCriterion>
const valms* eval_count_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    valms& res = emf.alloc_valms(threadnumber,mtdiscrete);
    res.v.iv = 0;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        BOOL_t tmp;
        mtconverttobool(*v,tmp);
        if (tmp)
            ++res.v.iv;
        qm.multipleadvance();
    }
    return &res;
}

namespace {

    const bool reg_quantifiers1 =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqsum, StorageMode::CPU, FilterMode::None},
            &eval_sum_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqsum, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_sum_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqproduct, StorageMode::CPU, FilterMode::None},
            &eval_product_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqproduct, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_product_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqmin, StorageMode::CPU, FilterMode::None},
            &eval_min_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqmin, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_min_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqmax, StorageMode::CPU, FilterMode::None},
            &eval_max_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqmax, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_max_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqrange, StorageMode::CPU, FilterMode::None},
            &eval_range_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqrange, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_range_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqaverage, StorageMode::CPU, FilterMode::None},
            &eval_average_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqaverage, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_average_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqtally, StorageMode::CPU, FilterMode::None},
            &eval_tally_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqtally, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_tally_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqcount, StorageMode::CPU, FilterMode::None},
            &eval_count_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqcount, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_count_cpu<true>);


} // namespace
