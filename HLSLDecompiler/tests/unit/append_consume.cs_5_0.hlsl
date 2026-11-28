struct Record
{
    uint2 value;
};

ConsumeStructuredBuffer<Record> inputRecords : register(u0);
AppendStructuredBuffer<Record> outputRecords : register(u1);
RWStructuredBuffer<uint> orderedCounter : register(u2);
RWBuffer<uint> outputValues : register(u3);

[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 12 * (tid.y + 2 * tid.z);
    Record record;
    record.value = uint2(index, index * 17 + 3);
    outputRecords.Append(record);

    if (index == 0)
    {
        Record consumed = inputRecords.Consume();
        outputValues[0] = consumed.value.x ^ consumed.value.y;
        uint slot = orderedCounter.DecrementCounter();
        outputValues[1] = orderedCounter[slot];
        outputValues[2] = slot;
    }
}
