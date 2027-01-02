//
// Created by peter on 2027-01-01.
//

//
// Created by peter on 2026-12-28.
//
#include "eval_quantifiers_factory.h"
#include "eval_records.h"

template <bool HasCriterion>
const valms* eval_exists_threaded(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    auto tc = emf.setthreadcountforeval(emf.thread_count);
    bool b = true;
    while (!qm.ended() && b) {
        WORKSPACEINDEX_t pos = 0;
        std::vector<valms*> ress;
        std::vector<uint8_t> c;
        if constexpr (HasCriterion)
        {
            qm.threadsafeadvancewithcriterion(pos,c,ress,tc);
            for (int m = 0; m < pos ; ++m)
                if (c[m])
                    b = !to_mtbool(*ress[m]).v.bv && b;
        } else
        {
            qm.threadsafeadvance(pos,ress,tc);

            for (int m = 0; m < pos ; ++m)
                b = !to_mtbool(*ress[m]).v.bv && b;
        }
        if (!b)
            return &TRUE_VALMS;
    }
    return &FALSE_VALMS;
}


template <bool HasCriterion, bool Extracted, bool Duplicated>
const valms* eval_set_threaded(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    auto tc = emf.setthreadcountforeval(emf.thread_count);
    if constexpr (Extracted && !HasCriterion)
    {
        valms& newres = emf.alloc_valms( threadnumber,mtset);
        newres.seti = qm.supersetpos[0].parent->clone();
        return &newres;
    }
    size_t i = 0;
    setitrsubset* subset = nullptr;
    if constexpr (Extracted)
    {
        if (qm.supersetpos.size() > 1)
            std::cerr << "supersetpos.size() > 1 not implemented yet" << std::endl;
        subset = make_setitr<setitrsubset>(qm.supersetpos[0].parent);
    }
    std::vector<const valms*> tot {};
    while (!qm.ended())
    {
        WORKSPACEINDEX_t pos = 0;
        std::vector<valms*> ress;
        std::vector<uint8_t> c;
        if constexpr (HasCriterion)
            qm.threadsafeadvancewithcriterion(pos,c,ress,tc);
        else
            qm.threadsafeadvance(pos,ress,tc);
        for (int m = 0; m < pos; ++m)
        {

            if constexpr (HasCriterion)
                if (!c[m])
                    continue;
            if constexpr (!Duplicated)
            {
                bool match = false;
                for (VERTEX_t j = 0; !match && j < tot.size(); j++)
                    match = match || mtareequal(*tot[j], *ress[m]);
                if (match)
                    continue;
            }
            // if constexpr (Extracted)
            // {
                // expect a data race here
                // std::cerr << "Not tested or supported: extracting in threaded\n";
                // for (int m = 0; m < pos ; ++m)
                // {
                    // if (c[m]) {
                        // subset->set(i);
                    // }
                    // i++;
                // }
                // continue;
            // }
            tot.push_back(ress[m]);
        }
    }
    valms& newres = emf.alloc_valms(threadnumber,mtset);
    if constexpr (!Extracted)
        idealizeset(tot,newres);
    else
    {
        subset->invalidate();
        newres.seti = subset;
    }
    return &newres;
}

namespace {
    const bool reg_quantifiers0 =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::Threaded, FilterMode::None},
            &eval_exists_threaded<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::Threaded, FilterMode::WithCriterion},
            &eval_exists_threaded<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::Threaded, FilterMode::None, SubsetMode::None},
            &eval_set_threaded<false,false,false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::Threaded, FilterMode::WithCriterion, SubsetMode::None},
            &eval_set_threaded<true,false,false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqset, StorageMode::Threaded, FilterMode::None, SubsetMode::WithSubset},
            &eval_set_threaded<false, true, false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqset, StorageMode::Threaded, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_set_threaded<true, true, false>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::Threaded, FilterMode::None, SubsetMode::None},
            &eval_set_threaded<false,false,true>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::Threaded, FilterMode::WithCriterion, SubsetMode::None},
            &eval_set_threaded<true,false,true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeset, StorageMode::Threaded, FilterMode::None, SubsetMode::WithSubset},
            &eval_set_threaded<false, true, true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeset, StorageMode::Threaded, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_set_threaded<true, true, true>);


} // namespace

